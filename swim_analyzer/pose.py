"""Finds the swimmer in each frame and returns 17 body points (COCO order)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import video

NOSE, L_EAR, R_EAR = 0, 3, 4
SHOULDER, ELBOW, WRIST = (5, 6), (7, 8), (9, 10)
HIP, KNEE, ANKLE = (11, 12), (13, 14), (15, 16)
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]

MODELS = {"fast": "yolo11n-pose.pt", "balanced": "yolo11m-pose.pt", "best": "yolo11x-pose.pt"}
CACHE_VERSION = 2
DETECT_SIZE = 1280  # the model works at 640, so larger pictures only cost time


@dataclass
class PoseTrack:
    path: Path
    times: np.ndarray        # real seconds, slow motion undone
    clip_times: np.ndarray   # seconds as shown by a video player
    index: np.ndarray        # frame number in the source file
    points: np.ndarray       # (frames, 17, 3): x, y, confidence in source pixels; NaN if absent
    width: int
    height: int
    stride: int

    @property
    def fps(self) -> float:
        return 1 / float(np.median(np.diff(self.times))) if len(self.times) > 1 else 30.0

    @property
    def coverage(self) -> float:
        return float(np.isfinite(self.points[:, 5, 0]).mean()) if len(self.points) else 0.0


def enhance(image: np.ndarray) -> np.ndarray:
    """Remove the blue-green cast and lift local contrast, as underwater footage needs."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.5, (8, 8)).apply(lab[..., 0])
    color = lab[..., 1:].astype(np.float32)
    lab[..., 1:] = np.clip(color - color.mean((0, 1)) + 128, 0, 255)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def unrotate(xy: np.ndarray, turns: int, width: int, height: int) -> np.ndarray:
    """Map points from np.rot90(image, turns) back to the original width x height image."""
    x, y = xy[..., 0], xy[..., 1]
    if turns == 1:
        x, y = width - 1 - y, x
    elif turns == 2:
        x, y = width - 1 - x, height - 1 - y
    elif turns == 3:
        x, y = y, height - 1 - x
    return np.stack([x, y], -1)


class Detector:
    def __init__(self, quality: str = "balanced"):
        import torch
        from ultralytics import YOLO

        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = YOLO(MODELS.get(quality, quality))

    def __call__(self, image: np.ndarray, turns: int):
        """People in `image`, looked for after turning it. Pose models are trained on upright
        people, so a horizontal swimmer is found far more reliably with the head turned up."""
        scale = min(1.0, DETECT_SIZE / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        turned = np.ascontiguousarray(np.rot90(enhance(image), turns))
        result = self.model(turned, verbose=False, imgsz=640, conf=0.15, device=self.device)[0]
        people = []
        if result.keypoints is None or result.keypoints.conf is None:
            return people
        for score, box, xy, conf in zip(
            result.boxes.conf.cpu().numpy(), result.boxes.xyxy.cpu().numpy(),
            result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy(),
        ):
            corners = unrotate(box.reshape(2, 2), turns, w, h)
            people.append((float(score), np.r_[corners.min(0), corners.max(0)] / scale,
                           np.c_[unrotate(xy, turns, w, h) / scale, conf]))
        return people


def _quality(person) -> float:
    score, box, points = person
    return score * float(points[5:, 2].mean()) * float(np.sqrt(np.prod(box[2:] - box[:2])))


def _choose_turns(detector, images) -> int:
    totals = np.zeros(4)
    for image in images:
        for turns in range(4):
            totals[turns] += max((_quality(p) for p in detector(image, turns)), default=0)
    return int(totals.argmax())


def _crop(image, box):
    h, w = image.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(box[2] - box[0], box[3] - box[1]) * 0.9
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
    return image[y0:y1, x0:x1], np.array([x0, y0])


def track(path: Path, start=0.0, end=None, speed=1.0, quality="balanced",
          cache: Path | None = None, progress=None) -> PoseTrack:
    """Follow one swimmer through the clip. `speed` is playback speed: 0.25 for 4x slow motion."""
    path = Path(path)
    fps, count, width, height = video.probe(path)
    stride = max(1, round(fps / speed / video.TARGET_FPS))
    key = hashlib.sha1(repr((CACHE_VERSION, path.name, path.stat().st_size, path.stat().st_mtime_ns,
                             float(start), end and float(end), float(speed), quality)).encode()).hexdigest()[:16]
    saved = cache / f"{key}.npz" if cache else None
    if saved and saved.exists():
        data = np.load(saved)
        index, points = data["index"], data["points"]
    else:
        index, points = _run(path, start, end, stride, quality, fps, count, progress)
        if saved:
            cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(saved, index=index, points=points)
    clip = index / fps
    return PoseTrack(path, clip * speed, clip, index, points, width, height, stride)


def _run(path, start, end, stride, quality, fps, count, progress):
    detector = Detector(quality)
    stop = min(count / fps, end if end is not None else count / fps)
    expected = max(1, int((stop - start) * fps / stride))
    wanted = max(1, expected // 8)
    samples = [im for i, (_, im) in enumerate(video.frames(path, start, end, stride * wanted)) if i < 8]
    if not samples:
        raise ValueError("The start and end times leave no video to analyze")
    turns = _choose_turns(detector, samples)

    index, points = [], []
    box, missed = None, 0
    for n, (i, image) in enumerate(video.frames(path, start, end, stride)):
        person = None
        if box is not None:
            view, offset = _crop(image, box)
            center = (box[:2] + box[2:]) / 2
            reach = max(box[2] - box[0], box[3] - box[1])
            near = []
            for score, b, p in detector(view, turns) if view.size else []:
                b = b + np.r_[offset, offset]
                p[:, :2] += offset
                if np.linalg.norm((b[:2] + b[2:]) / 2 - center) < reach * 0.45:
                    near.append((score, b, p))
            person = max(near, key=_quality, default=None)
        if person is None and (box is None or missed >= 3):
            person = max(detector(image, turns), key=_quality, default=None)
        if person is None:
            missed += 1
            points.append(np.full((17, 3), np.nan))
            if missed >= 10:
                box = None
            if missed % 25 == 0:  # the swimmer may have turned round
                other = _choose_turns(detector, [image])
                turns = other
        else:
            missed = 0
            box = person[1] if box is None else 0.6 * box + 0.4 * person[1]
            points.append(person[2])
        index.append(i)
        if progress:
            progress(min(1.0, (n + 1) / expected))
    return np.array(index), np.array(points, float).reshape(-1, 17, 3)
