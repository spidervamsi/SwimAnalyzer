"""Decides whether the tracked skeleton really is the swimmer's body.

A pose model can lock on to the wrong limbs and still be sure of itself, so its own confidence
says little. These checks look at the shape instead: a body that no swimmer could have, or that
turns round between two frames, was tracked wrongly.
"""
from __future__ import annotations

import warnings

import numpy as np

from .pose import ANKLE, HIP, KNEE, SHOULDER

MIN_SEEN = 0.5    # share of frames with a swimmer in them
MIN_SOUND = 0.75  # share of those frames whose skeleton makes sense


def _rolling_median(values: np.ndarray, width: int) -> np.ndarray:
    return np.stack([np.nanmedian(values[max(0, i - width):i + width + 1], axis=0) for i in range(len(values))])


def sound_frames(points: np.ndarray, fps: float, view: str, min_confidence: float = 0.35) -> np.ndarray:
    """True for every frame whose skeleton could be a freestyle swimmer seen from `view`."""
    xy = np.where(points[..., 2:] < min_confidence, np.nan, points[..., :2])
    second = max(2, int(fps))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # frames with no swimmer
        shoulders, hips = np.nanmean(xy[:, SHOULDER], 1), np.nanmean(xy[:, HIP], 1)
        if view == "front":
            # Shoulders keep their order and never stand on end; their width changes only gradually.
            line = xy[:, SHOULDER[0]] - xy[:, SHOULDER[1]]
            facing = np.sign(np.nanmedian(line[:, 0])) or 1.0
            tilt = np.degrees(np.arctan2(np.abs(line[:, 1]), line[:, 0] * facing))
            width = np.linalg.norm(line, axis=1)
            size = width / _rolling_median(width, second)
            return (tilt < 80) & (size > 0.4) & (size < 2)
        trunk = shoulders - hips
        length = np.linalg.norm(trunk, axis=1)
        usual = _rolling_median(length, second)
        size = length / usual
        heading = _rolling_median(trunk / length[:, None], second)
        turned = np.degrees(np.arccos(np.clip(
            (trunk * heading).sum(1) / (length * np.linalg.norm(heading, axis=1)), -1, 1)))
        sound = (size > 0.55) & (size < 1.8) & (turned < 35)
        # Knees and ankles trail behind the hips. Hidden ones prove nothing either way.
        for joints, least in ((KNEE, 0.0), (ANKLE, 0.35)):
            for j in joints:
                back = -((xy[:, j] - hips) * heading).sum(1) / usual
                sound &= ~(back < least)
    return sound


def problem(points: np.ndarray, sound: np.ndarray) -> str | None:
    """Why the clip should not be scored, or None if the tracking holds up."""
    seen = np.isfinite(points[:, SHOULDER[0], 0])
    if seen.mean() < MIN_SEEN:
        return (f"The swimmer was found in only {seen.mean():.0%} of frames, so this clip was not scored. "
                "Trim it to the part where the whole body is close and in view.")
    share = (sound & seen).sum() / seen.sum()
    if share < MIN_SOUND:
        return (f"The tracking did not match a swimmer's body in {1 - share:.0%} of frames, so this clip was not "
                "scored. Film square to the swimmer with the whole body in frame, or try the best quality setting.")
    return None
