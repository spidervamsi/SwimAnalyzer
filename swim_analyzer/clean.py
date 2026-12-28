"""Turns raw per-frame detections into smooth, consistently labelled joint paths."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from .pose import ANKLE, ELBOW, HIP, KNEE, SHOULDER, WRIST

MIN_CONFIDENCE = 0.35
MAX_GAP = 0.2  # seconds that may be bridged by interpolation


def fix_left_right(points: np.ndarray) -> np.ndarray:
    """Undo left/right label flips, common in side views, by keeping each limb continuous."""
    points = points.copy()
    core = points[:, [*SHOULDER, *HIP], :2]
    center = np.nansum(core, 1) / np.maximum(np.isfinite(core).sum(1), 1)
    for joints in ((SHOULDER,), (ELBOW, WRIST), (HIP,), (KNEE, ANKLE)):
        left, right = [j[0] for j in joints], [j[1] for j in joints]
        previous = velocity = None
        for t in range(len(points)):
            now = points[t][[*left, *right], :2] - center[t]
            if not np.isfinite(now).all():
                continue
            swapped = np.r_[now[len(left):], now[:len(left)]]
            if previous is not None:
                guess = previous + velocity
                if np.linalg.norm(swapped - guess) < 0.8 * np.linalg.norm(now - guess):
                    points[t][[*left, *right]] = points[t][[*right, *left]]
                    now = swapped
                velocity = 0.5 * velocity + 0.5 * np.clip(now - previous, -40, 40)
            else:
                velocity = np.zeros_like(now)
            previous = now
    return points


def orient(points: np.ndarray, view: str) -> np.ndarray:
    """Name left and right from anatomy. Seen from the front, above or below, the tracker cannot
    tell chest from back and flips the whole body between frames, but a freestyle swimmer is always
    chest down, so their left is always on the same side of the picture."""
    if view == "side":
        return points
    points = points.copy()
    xy = points[..., :2]
    if view == "front":
        across = np.tile([1.0, 0.0], (len(points), 1))
    else:
        trunk = xy[:, SHOULDER].mean(1) - xy[:, HIP].mean(1)
        across = np.stack([-trunk[:, 1], trunk[:, 0]], 1) * (-1 if view == "top" else 1)
    for (left, right), pairs in ((SHOULDER, (SHOULDER, ELBOW, WRIST)), (HIP, (HIP, KNEE, ANKLE))):
        wrong = ((xy[:, left] - xy[:, right]) * across).sum(1) < 0
        for a, b in pairs:
            points[np.ix_(wrong, [a, b])] = points[np.ix_(wrong, [b, a])]
    return points


def drop_impossible(points: np.ndarray, view: str) -> np.ndarray:
    """Discard limbs whose shape no swimmer could make, so tracking slips are not scored as faults."""
    if view not in ("side", "bottom", "top"):
        return points
    points = points.copy()
    xy = points[..., :2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames with no swimmer
        trunk = np.nanmedian(np.linalg.norm(xy[:, SHOULDER] - xy[:, HIP], axis=2), axis=1)
    if not np.isfinite(trunk).any():
        return points
    trunk = np.nanmedian(trunk)

    def length(a, b):
        return np.linalg.norm(xy[:, a] - xy[:, b], axis=1) / trunk

    for side in (0, 1):
        s, e, w = SHOULDER[side], ELBOW[side], WRIST[side]
        h, k, a = HIP[side], KNEE[side], ANKLE[side]
        thigh, shin = length(h, k), length(k, a)
        # Legs stay close to the picture plane, so they cannot look very short.
        bad = (thigh < 0.4) | (thigh > 1.4) | (shin < 0.35) | (shin > 1.4) | (length(h, a) < 0.45)
        points[bad, k], points[bad, a] = np.nan, np.nan
        # Arms do foreshorten, so only the extremes are ruled out.
        bad = (length(s, e) > 1.1) | (length(e, w) > 1.1) | (length(s, w) < 0.12)
        points[bad, e], points[bad, w] = np.nan, np.nan
    return points


def _smooth(values: np.ndarray, fps: float) -> np.ndarray:
    out = np.full_like(values, np.nan)
    good = np.flatnonzero(np.isfinite(values))
    if len(good) < 5:
        return out
    gap = max(1, int(MAX_GAP * fps))
    window = max(5, int(0.2 * fps) // 2 * 2 + 1)
    for run in np.split(good, np.flatnonzero(np.diff(good) > gap + 1) + 1):
        if len(run) < 5:
            continue
        span = np.arange(run[0], run[-1] + 1)
        filled = np.interp(span, run, values[run])
        filled = median_filter(filled, 3, mode="nearest")
        if len(span) >= window:
            filled = savgol_filter(filled, window, 2)
        out[span] = filled
    return out


def clean(points: np.ndarray, fps: float, view: str = "side") -> np.ndarray:
    """(frames, 17, 2) smoothed positions, NaN where the joint was not seen."""
    points = points.copy()
    points[points[..., 2] < MIN_CONFIDENCE] = np.nan
    points = drop_impossible(points, view)
    if view == "side":  # the other views are named by anatomy, see orient()
        points = fix_left_right(points)
    out = np.empty(points.shape[:2] + (2,))
    for joint in range(17):
        for axis in range(2):
            out[:, joint, axis] = _smooth(points[:, joint, axis], fps)
    return out
