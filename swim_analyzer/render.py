"""Draws the skeleton on the video and cuts out still pictures."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import video
from .analyze import ClipResult
from .pose import BONES

GOOD, BAD, WHITE = (120, 220, 90), (60, 70, 240), (255, 255, 255)


def draw(image, joints, bad=()):
    """Skeleton over the image; limbs in `bad` are red."""
    thick = max(2, round(image.shape[1] / 640))
    for a, b in BONES:
        if np.isfinite(joints[[a, b]]).all():
            color = BAD if a in bad and b in bad else GOOD
            cv2.line(image, *(tuple(int(v) for v in joints[j]) for j in (a, b)), color, thick * 2, cv2.LINE_AA)
    for j in range(5, 17):
        if np.isfinite(joints[j]).all():
            cv2.circle(image, tuple(int(v) for v in joints[j]), thick * 2, WHITE, -1, cv2.LINE_AA)
    return image


def label(image, text, row=0, color=WHITE):
    size = image.shape[1] / 1100
    y = int(36 * size * (row + 1) + 8)
    cv2.putText(image, text, (int(14 * size), y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), max(3, int(5 * size)), cv2.LINE_AA)
    cv2.putText(image, text, (int(14 * size), y), cv2.FONT_HERSHEY_SIMPLEX, size, color, max(1, int(2 * size)), cv2.LINE_AA)


def _cutout(image, joints, width=640, height=400):
    seen = joints[np.isfinite(joints[:, 0])]
    h, w = image.shape[:2]
    if not len(seen):
        return cv2.resize(image, (width, height))
    lo, hi = seen.min(0), seen.max(0)
    cx, cy = (lo + hi) / 2
    half_w = max((hi[0] - lo[0]) * 0.65, (hi[1] - lo[1]) * 0.65 * width / height, w * 0.1)
    half_w = min(half_w, w / 2, h / 2 * width / height)
    half_h = half_w * height / width
    cx, cy = np.clip(cx, half_w, w - half_w), np.clip(cy, half_h, h - half_h)
    part = image[int(cy - half_h):int(cy + half_h), int(cx - half_w):int(cx + half_w)]
    return cv2.resize(part, (width, height), interpolation=cv2.INTER_AREA)


def stills(clip: ClipResult, wanted: dict) -> dict:
    """{key: (sample frame, joints to mark red)} -> {key: JPEG bytes}."""
    by_source = {}
    for key, (frame, bad) in wanted.items():
        by_source.setdefault(int(clip.track.index[frame]), []).append((key, frame, bad))
    out = {}
    if not by_source:
        return out
    for i, image in video.frames(clip.track.path):
        for key, frame, bad in by_source.pop(i, []):
            picture = _cutout(draw(image.copy(), clip.points[frame], bad), clip.points[frame])
            out[key] = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
        if not by_source:
            break
    return out


def annotate(clip: ClipResult, target: Path) -> None:
    """Whole clip with the skeleton, and each fault named as it happens."""
    track, fps = clip.track, clip.track.fps
    hold = int(fps * 0.35)
    events: dict[int, list] = {}
    for finding in clip.findings:
        if finding.rule.key == "stroke_rate":
            continue
        for s in finding.samples:
            if finding.rule.error(s.value) >= 10:
                for f in range(s.frame - hold // 2, s.frame + hold):
                    events.setdefault(f, []).append((finding.rule, s))
    scale = min(1.0, 1280 / track.width)
    size = int(track.width * scale), int(track.height * scale)
    shown = 1 / float(np.median(np.diff(track.clip_times))) if len(track.clip_times) > 1 else 30
    writer = video.Writer(target, shown, *size)
    row = {int(i): n for n, i in enumerate(track.index)}
    try:
        for i, image in video.frames(track.path, track.clip_times[0], None, track.stride):
            n = row.get(i)
            if n is None:
                break
            active = {r.key: (r, s) for r, s in events.get(n, [])}
            bad = {j for r, _ in active.values() for j in r.joints}
            small = cv2.resize(image, size)
            draw(small, clip.points[n] * scale, bad)
            pulls = sum(f <= n for f, _ in clip.strokes)
            label(small, f"{track.clip_times[n]:.1f}s   pulls: {pulls}")
            for k, (rule, s) in enumerate(active.values()):
                side = f"{s.side} " if s.side else ""
                unit = " deg" if rule.unit == "°" else ""
                label(small, f"{side}{rule.name}: {s.value:.{rule.decimals}f}{unit}".capitalize(), k + 1, (90, 110, 255))
            writer.write(small)
    finally:
        writer.close()
