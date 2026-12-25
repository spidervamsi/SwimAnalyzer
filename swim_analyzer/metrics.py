"""Measures technique from cleaned joint paths. Every measurement keeps its frame number,
so the report can show exactly where it happened."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .pose import ANKLE, ELBOW, HIP, KNEE, L_EAR, NOSE, R_EAR, SHOULDER, WRIST

SIDES = ("left", "right")


@dataclass
class Sample:
    frame: int
    value: float
    side: str = ""


def _angle(a, b, c):
    """Angle at b in degrees."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _middle(p, pair):
    """Midpoint of a pair of joints, or the visible one."""
    with np.errstate(all="ignore"):
        both = p[:, list(pair)]
        seen = np.isfinite(both[..., 0]).sum(1)
        return np.where(seen[:, None] > 0, np.nansum(both, 1) / np.maximum(seen, 1)[:, None], np.nan)


def _rolling(values, width):
    """Rolling median along the first axis, ignoring gaps."""
    values = np.asarray(values, float)
    out = np.full_like(values, np.nan)
    for i in range(len(values)):
        part = values[max(0, i - width):i + width + 1]
        ok = np.isfinite(part) if part.ndim == 1 else np.isfinite(part).all(1)
        if ok.any():
            out[i] = np.median(part[ok], axis=0)
    return out


def _peaks(signal, fps, gap, prominence):
    """Peak positions within each unbroken stretch of a signal."""
    found = []
    good = np.flatnonzero(np.isfinite(signal))
    if not len(good):
        return found
    for run in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
        if len(run) >= 5:
            peaks, _ = find_peaks(signal[run], distance=max(1, int(gap * fps)), prominence=prominence)
            found += [int(run[k]) for k in peaks]
    return found


class Body:
    """Joint positions in the swimmer's own frame: `along` points to the head, `across` is sideways."""

    def __init__(self, p, fps, view):
        self.p, self.fps, self.view = p, fps, view
        self.shoulders, self.hips = _middle(p, SHOULDER), _middle(p, HIP)
        trunk = self.shoulders - self.hips
        self.trunk = _rolling(np.linalg.norm(trunk, axis=1), int(fps))
        axis = _rolling(trunk, max(1, int(fps * 0.25)))
        if view == "front":
            axis = np.tile([0.0, -1.0], (len(p), 1))
        with np.errstate(all="ignore"):
            self.along = axis / np.linalg.norm(axis, axis=1, keepdims=True)
        across = np.stack([-self.along[:, 1], self.along[:, 0]], 1)
        if view == "side":  # make it point down in the picture
            across *= np.where(across[:, 1:] < 0, -1, 1)
        self.across = across
        width = p[:, SHOULDER[0]] - p[:, SHOULDER[1]]
        # Which way the swimmer's left lies; constant within a clip.
        self.left_sign = np.sign(np.nanmedian((width * across).sum(1))) or 1.0
        span = np.linalg.norm(width, axis=1)
        self.shoulder_width = np.full(len(p), np.nan)
        w = int(2 * fps)
        for i in range(len(p)):  # the width seen when the shoulders are flat to the camera
            part = span[max(0, i - w):i + w + 1]
            part = part[np.isfinite(part)]
            if len(part):
                self.shoulder_width[i] = np.percentile(part, 92)

    def local(self, vector):
        return (vector * self.along).sum(-1), (vector * self.across).sum(-1)


def pulls(body: Body) -> list[tuple[int, int]]:
    """(frame, arm) each time a hand passes under the shoulder during the pull."""
    p, found = body.p, []
    for arm in (0, 1):
        reach = p[:, WRIST[arm]] - p[:, SHOULDER[arm]]
        if body.view == "front":
            drop = reach[:, 1] / body.shoulder_width
            found += [(f, arm) for f in _peaks(drop, body.fps, 0.65, 0.5) if drop[f] > 0.5]
            continue
        forward, down = body.local(reach)
        forward, down = forward / body.trunk, down / body.trunk
        elbow_down = body.local(p[:, ELBOW[arm]] - p[:, SHOULDER[arm]])[1] / body.trunk
        ahead = crossed = None
        for t in range(len(p)):
            if not np.isfinite(forward[t]):
                if ahead is not None and t - ahead > body.fps * 0.8:
                    ahead = crossed = None
                continue
            if forward[t] > 0.25:
                ahead, crossed = t, None
            elif ahead is not None:
                if crossed is None and forward[t] <= 0:
                    crossed = t
                if t - ahead > body.fps * 1.5:
                    ahead = crossed = None
                elif forward[t] < -0.2 and crossed is not None:
                    # From the side, hand and elbow must hang below the shoulder. Otherwise the
                    # arm is recovering, or the tracker has slipped.
                    if body.view != "side" or (down[crossed] > 0.35 and elbow_down[crossed] > 0.05):
                        found.append((crossed, arm))
                    ahead = crossed = None
    found.sort()
    kept = []
    for f, arm in found:
        # One arm cannot pull twice within 0.6 s,
        # and both arms never pull together in freestyle: that is one arm tracked twice.
        if not any(f - g < (0.6 if a == arm else 0.25) * body.fps for g, a in kept):
            kept.append((f, arm))
    return kept


def _stroke_rate(body, strokes):
    out = []
    for arm in (0, 1):
        own = [f for f, a in strokes if a == arm]
        for a, b in zip(own, own[1:]):
            seconds = (b - a) / body.fps
            if 0.65 <= seconds <= 4:
                out.append(Sample(b, 60 / seconds, SIDES[arm]))
    if len(out) < 2:  # short clips: use left-to-right gaps, each half a cycle
        for (a, arm_a), (b, arm_b) in zip(strokes, strokes[1:]):
            seconds = (b - a) / body.fps
            if arm_a != arm_b and 0.35 <= seconds <= 2:
                out.append(Sample(b, 30 / seconds))
    return out


def _elbow_pull(body, strokes):
    p = body.p
    out = []
    for f, arm in strokes:
        value = _angle(p[f, SHOULDER[arm]], p[f, ELBOW[arm]], p[f, WRIST[arm]])
        if value > 40:  # tighter than this is a tracking slip
            out.append(Sample(f, value, SIDES[arm]))
    return out


def _catch(body, strokes):
    p, out = body.p, []
    for f, arm in strokes:
        first = max(0, f - int(body.fps * 1.2))
        reach = p[first:f + 1, WRIST[arm]] - p[first:f + 1, SHOULDER[arm]]
        fwd = (reach * body.along[first:f + 1]).sum(1)
        down = (reach * body.across[first:f + 1]).sum(1)
        turn = np.degrees(np.arctan2(down, fwd))
        early = np.flatnonzero(turn < 45)
        if not len(early) or early[-1] + 1 >= len(turn):
            continue
        t = first + early[-1] + 1
        def pitch(vector):
            a, b = (vector * body.along[t]).sum(), (vector * body.across[t]).sum()
            return np.degrees(np.arctan2(b, a))
        value = pitch(p[t, WRIST[arm]] - p[t, ELBOW[arm]]) - pitch(p[t, ELBOW[arm]] - p[t, SHOULDER[arm]])
        value = (value + 180) % 360 - 180
        if abs(value) < 100:  # beyond this the elbow would bend the wrong way
            out.append(Sample(t, value, SIDES[arm]))
    return out


def _windows(body, values, seconds=1.0):
    """Median of a steady quantity in each window, so one bad frame cannot matter."""
    step, out = max(3, int(seconds * body.fps)), []
    for a in range(0, len(values), step):
        part = values[a:a + step]
        ok = np.flatnonzero(np.isfinite(part))
        if len(ok) >= step * 0.4:
            mid = np.median(part[ok])
            out.append(Sample(a + int(ok[np.abs(part[ok] - mid).argmin()]), float(mid)))
    return out


def _swing(body, values, seconds=1.6):
    """Half of the peak-to-peak swing in each window."""
    step, out = max(5, int(seconds * body.fps)), []
    for a in range(0, len(values), step):
        part = values[a:a + step]
        ok = np.flatnonzero(np.isfinite(part))
        if len(ok) >= step * 0.6:
            lo, hi = np.percentile(part[ok], [4, 96])
            worst = ok[np.abs(part[ok] - np.median(part[ok])).argmax()]
            out.append(Sample(a + int(worst), float(hi - lo) / 2))
    return out


def _leg_line(body):
    """Angle of the legs from the line of the trunk; from the side, positive is down."""
    back, across = body.local(_middle(body.p, ANKLE) - body.hips)
    angle = np.degrees(np.arctan2(across, -back))
    return np.where(np.abs(angle) < 70, angle, np.nan)  # further than this is a tracking slip


def _roll(body):
    line = body.p[:, SHOULDER[0]] - body.p[:, SHOULDER[1]]
    if body.view == "front":
        angle = np.degrees(np.arctan2(line[:, 1], line[:, 0] * np.sign(np.nanmedian(line[:, 0]) or 1)))
        return _swing(body, angle)
    # From above or below, rolling makes the shoulders look narrower.
    ratio = np.clip(np.abs((line * body.across).sum(1)) / body.shoulder_width, 0, 1)
    angle, step, out = np.degrees(np.arccos(ratio)), max(5, int(1.6 * body.fps)), []
    for a in range(0, len(angle), step):
        ok = np.flatnonzero(np.isfinite(angle[a:a + step]))
        if len(ok) >= step * 0.6:
            part = angle[a:a + step][ok]
            top = np.percentile(part, 92)
            out.append(Sample(a + int(ok[np.abs(part - top).argmin()]), float(top)))
    return out


def _crossover(body, strokes):
    """Hand position while it is stretched out in front: 0 center line, 1 shoulder line."""
    p, out = body.p, []
    half = body.shoulder_width / 2
    for f, arm in strokes:
        first = max(0, f - int(body.fps * 1.0))
        frames = np.arange(first, f + 1)
        hand = p[frames, WRIST[arm]] - body.shoulders[frames]
        along = (hand * body.along[frames]).sum(1)
        side = (hand * body.across[frames]).sum(1) * body.left_sign * (1 if arm == 0 else -1) / half[frames]
        if body.view == "front":
            reach_ok = np.abs(along) < body.shoulder_width[frames] * 0.7
        else:
            reach_ok = along > 0.45 * body.trunk[frames]
        ok = np.flatnonzero(reach_ok & np.isfinite(side))
        if len(ok) >= 2:
            k = ok[np.argsort(side[ok])[len(ok) // 5]]  # close to the innermost point
            out.append(Sample(int(frames[k]), float(side[k]), SIDES[arm]))
    return out


def face_up(p: np.ndarray, fps: float) -> bool:
    """From the side: knees only bend one way, so they sit above the hip-ankle line in backstroke."""
    body, votes = Body(p, fps, "side"), []
    for h, k, a in zip(HIP, KNEE, ANKLE):
        leg = p[:, a] - p[:, h]
        t = ((p[:, k] - p[:, h]) * leg).sum(1) / (leg**2).sum(1)
        _, off = body.local(p[:, k] - (p[:, h] + t[:, None] * leg))
        votes.append(off / body.trunk)
    votes = np.concatenate(votes)
    votes = votes[np.abs(votes) > 0.08]  # clearly bent knees only
    return len(votes) >= fps and float((votes < 0).mean()) > 0.7


def measure(p: np.ndarray, fps: float, view: str) -> tuple[dict[str, list[Sample]], list[tuple[int, int]]]:
    """All measurements a camera angle allows, and the detected pulls."""
    body = Body(p, fps, view)
    strokes = pulls(body)
    out = {"stroke_rate": _stroke_rate(body, strokes)}
    if view in ("side", "front"):
        out["elbow_pull"] = _elbow_pull(body, strokes)
    if view != "side":
        out["crossover"] = _crossover(body, strokes)
        out["roll"] = _roll(body)

    if view == "side":
        out["catch"] = _catch(body, strokes)
        out["leg_drop"] = _windows(body, _leg_line(body))
        trunk = body.shoulders - body.hips
        out["body_tilt"] = _windows(body, np.degrees(np.arctan2(-trunk[:, 1], np.abs(trunk[:, 0]))))
        forward, down = body.local(_middle(p, (L_EAR, R_EAR, NOSE)) - body.shoulders)
        out["head"] = _windows(body, np.degrees(np.arctan2(-down, forward)))
        out["knee_bend"] = [
            Sample(f, float(bend[f]), SIDES[leg])
            for leg in (0, 1)
            for bend in [180 - _angle(p[:, HIP[leg]], p[:, KNEE[leg]], p[:, ANKLE[leg]])]
            for f in _peaks(bend, fps, 0.25, 8)
            if bend[f] < 135  # a swimmer's heel does not reach the thigh
        ]
        _, gap = body.local(p[:, ANKLE[0]] - p[:, ANKLE[1]])
        out["kick_size"] = _windows_max(body, np.abs(gap) / body.trunk)
    elif view in ("bottom", "top"):
        out["snaking"] = _swing(body, _leg_line(body))
        _, gap = body.local(p[:, ANKLE[0]] - p[:, ANKLE[1]])
        out["scissor"] = _windows_max(body, np.abs(gap) / body.shoulder_width)
    return {k: [s for s in v if np.isfinite(s.value)] for k, v in out.items()}, strokes


def _windows_max(body, values, seconds=1.0):
    step, out = max(3, int(seconds * body.fps)), []
    for a in range(0, len(values), step):
        ok = np.flatnonzero(np.isfinite(values[a:a + step]))
        if len(ok) >= step * 0.4:
            part = values[a:a + step][ok]
            top = np.percentile(part, 90)
            out.append(Sample(a + int(ok[np.abs(part - top).argmin()]), float(top)))
    return out
