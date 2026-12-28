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


def _follow(clip: ClipResult) -> tuple[np.ndarray, int, int] | None:
    """Top left corners and size of a window that travels with the swimmer, or None if they already fill the picture."""
    points, track = clip.points, clip.track
    seen = np.flatnonzero(np.isfinite(points[..., 0]).sum(1) >= 6)
    if len(seen) < 5:
        return None
    lo, hi = np.nanmin(points[seen], 1), np.nanmax(points[seen], 1)
    span = np.percentile(hi - lo, 95, axis=0) * 1.35
    w = max(span[0], span[1] * 0.75, 320)
    h = max(span[1], span[0] * 0.56, 240)
    w, h = int(min(w, track.width)) // 2 * 2, int(min(h, track.height)) // 2 * 2
    if w * h > 0.5 * track.width * track.height:
        return None
    n, half = np.arange(len(points)), max(1, int(track.fps / 2))
    middle = np.stack([np.interp(n, seen, ((lo + hi) / 2)[:, k]) for k in (0, 1)], 1)
    middle = np.stack([middle[max(0, i - half):i + half + 1].mean(0) for i in n])
    corner = np.clip(middle - [w / 2, h / 2], 0, [track.width - w, track.height - h])
    return corner.astype(int), w, h


def annotate(clip: ClipResult, target: Path) -> None:
    """Whole clip with the skeleton, and each fault named as it happens. Zooms in on a small swimmer."""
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
    follow = _follow(clip)
    corners, wide, high = follow or (np.zeros((len(track.index), 2), int), track.width, track.height)
    scale = min(1.0, 1280 / wide, 960 / high)
    size = int(wide * scale) // 2 * 2, int(high * scale) // 2 * 2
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
            x, y = corners[n]
            small = cv2.resize(image[y:y + high, x:x + wide], size, interpolation=cv2.INTER_AREA)
            draw(small, (clip.points[n] - corners[n]) * scale, bad)
            pulls = sum(f <= n for f, _ in clip.strokes)
            label(small, f"{track.clip_times[n]:.1f}s   pulls: {pulls}")
            for k, (rule, s) in enumerate(active.values()):
                side = f"{s.side} " if s.side else ""
                unit = " deg" if rule.unit == "°" else ""
                label(small, f"{side}{rule.name}: {s.value:.{rule.decimals}f}{unit}".capitalize(), k + 1, (90, 110, 255))
            writer.write(small)
    finally:
        writer.close()
