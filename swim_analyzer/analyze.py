"""Runs a clip through tracking, measurement and scoring."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .clean import clean, orient
from .metrics import Sample, face_up, measure
from .pose import PoseTrack, track
from .rules import RULES, VIEWS, Rule
from .trust import problem, sound_frames

MIN_SAMPLES = 2


@dataclass
class Finding:
    rule: Rule
    view: str
    samples: list[Sample]
    confidence: str
    reference: float | None = None
    reference_sample: Sample | None = None
    side: str = ""  # set when the fault is on one arm or leg only

    @property
    def value(self) -> float:
        return float(np.median([s.value for s in self.samples]))

    @property
    def error(self) -> float:
        """Average error over every measurement, 0-100."""
        return float(np.mean([self.rule.error(s.value) for s in self.samples]))

    @property
    def fault_rate(self) -> float:
        return float(np.mean([self.rule.error(s.value) > 0 for s in self.samples]))

    @property
    def worst(self) -> Sample:
        """The clearest example of the usual fault."""
        middle = sum(self.rule.target) / 2
        usual = [s for s in self.samples if (s.value < middle) == self.too_low] or self.samples
        return max(usual, key=lambda s: self.rule.error(s.value))

    @property
    def _sides(self) -> tuple[tuple[int, float], tuple[int, float]]:
        """(count, total error) below and above the target."""
        lo, hi = self.rule.target
        below = [self.rule.error(s.value) for s in self.samples if s.value < lo]
        above = [self.rule.error(s.value) for s in self.samples if s.value > hi]
        return (len(below), sum(below)), (len(above), sum(above))

    @property
    def too_low(self) -> bool:
        """Which side of the target the fault is usually on."""
        below, above = self._sides
        return below > above

    @property
    def consistent(self) -> bool:
        """The same fault in at least a third of measurements, rather than a one-off."""
        return max(self._sides)[0] >= len(self.samples) / 3

    @property
    def weight(self) -> float:
        return self.rule.weight * {"high": 1, "medium": 0.7, "low": 0.35}[self.confidence]

    def side_value(self, side: str) -> float | None:
        values = [s.value for s in self.samples if s.side == side]
        return float(np.median(values)) if values else None


@dataclass
class ClipResult:
    view: str
    track: PoseTrack
    points: np.ndarray
    strokes: list[tuple[int, int]]
    findings: list[Finding]
    missing: list[Rule]
    warnings: list[str] = field(default_factory=list)
    scored: bool = True


def _confidence(track: PoseTrack, points: np.ndarray, rule: Rule, samples: list[Sample], sound: float) -> str:
    seen = track.points[[s.frame for s in samples]][:, list(rule.joints), 2]
    clarity = float(np.nan_to_num(seen).mean())
    usable = float(np.isfinite(points[:, list(rule.joints), 0]).mean())
    if len(samples) >= 5 and clarity > 0.7 and usable > 0.7 and sound > 0.9:
        return "high"
    if len(samples) >= 3 and clarity > 0.5:
        return "medium"
    return "low"


def analyze_clip(path, view, start=0.0, end=None, speed=1.0, quality="balanced",
                 cache=None, progress=None) -> ClipResult:
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view!r}; use one of {', '.join(VIEWS)}")
    return evaluate(track(Path(path), start, end, speed, quality, cache, progress), view)


def evaluate(tracked: PoseTrack, view: str) -> ClipResult:
    tracked = replace(tracked, points=orient(tracked.points, view))
    sound = sound_frames(tracked.points, tracked.fps, view)
    seen = np.isfinite(tracked.points[:, 5, 0])
    # Frames where the tracker slipped are left out, so a slip is never reported as a fault.
    points = clean(np.where(sound[:, None, None], tracked.points, np.nan), tracked.fps, view)

    def refuse(why):
        # Show what the tracker really drew, so the reason can be seen in the video.
        shown = clean(tracked.points, tracked.fps, view)
        return ClipResult(view, tracked, shown, [], [], [RULES[k] for k in VIEWS[view]], [why], False)

    if seen.sum() < 5:
        return refuse("No swimmer could be followed in this clip. Film closer, with the whole body in frame.")
    why = problem(tracked.points, sound)
    if why:
        return refuse(why)
    if np.isfinite(points[:, 5, 0]).sum() < 5:
        return refuse("The swimmer could not be followed for long enough to measure anything.")
    measured, strokes = measure(points, tracked.fps, view)
    if not strokes:
        return refuse("No freestyle arm pull was found, so this clip was not scored. It may be another stroke, "
                      "a glide or a turn, or the arms may be hidden.")
    share = float((sound & seen).sum() / seen.sum())
    findings, missing = [], []
    for key in VIEWS[view]:
        samples = measured.get(key, [])
        if len(samples) < MIN_SAMPLES:
            missing.append(RULES[key])
        else:
            findings.append(Finding(RULES[key], view, samples, _confidence(tracked, points, RULES[key], samples, share)))
    warnings = []
    on_back = view == "side" and face_up(points, tracked.fps)
    if on_back:
        warnings.append("This looks like swimming on the back. The targets are for freestyle, so it was not scored.")
    if tracked.coverage < 0.6:
        warnings.append(f"The swimmer was visible to the tracker in only {tracked.coverage:.0%} of frames, "
                        "so treat these numbers with care.")
    if len(strokes) < 4:
        warnings.append(f"Arm pulls found: {len(strokes)}. A clip with 4 or more is much more reliable.")
    return ClipResult(view, tracked, points, strokes, findings, missing, warnings, not on_back)


def add_reference(clips: list[ClipResult], reference: ClipResult) -> None:
    """Attach the reference swimmer's values to the clip filmed from the same angle."""
    if not reference.scored:
        return
    theirs = {f.rule.key: f for f in reference.findings}
    for clip in clips:
        if clip.view != reference.view:
            continue
        for finding in clip.findings:
            other = theirs.get(finding.rule.key)
            if other:
                finding.reference = other.value
                finding.reference_sample = min(other.samples, key=lambda s: abs(s.value - other.value))


def overall_error(clips: list[ClipResult]) -> float | None:
    """Weighted average error. A rule seen from two angles counts once, at its more certain view."""
    best: dict[str, Finding] = {}
    for f in (f for c in clips if c.scored for f in c.findings):
        if f.rule.key not in best or f.weight > best[f.rule.key].weight:
            best[f.rule.key] = f
    total = sum(f.weight for f in best.values())
    return sum(f.weight * f.error for f in best.values()) / total if total else None


def corrections(clips: list[ClipResult], threshold: float = 10.0) -> list[tuple[ClipResult, Finding]]:
    """Faults worth acting on, most important first."""
    faults = []
    for c in clips:
        for f in c.findings if c.scored else []:
            if f.error >= threshold and f.consistent:
                faults.append((c, f))
                continue
            # A fault on one arm can be hidden by the other arm being fine.
            for side in ("left", "right"):
                own = replace(f, side=side, samples=[s for s in f.samples if s.side == side])
                if len(own.samples) >= 3 and own.error >= threshold and own.fault_rate > 0.6 and own.consistent:
                    faults.append((c, own))
    return sorted(faults, key=lambda cf: -cf[1].error * cf[1].weight)
