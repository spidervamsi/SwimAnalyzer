"""Writes the HTML report and a JSON copy of the numbers."""
from __future__ import annotations

import base64
import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from . import render
from .analyze import ClipResult, Finding, corrections, overall_error


def show(finding: Finding, value: float | None) -> str:
    if value is None:
        return "–"
    text = f"{value:.{finding.rule.decimals}f}"
    return text + ("°" if finding.rule.unit == "°" else f" {finding.rule.unit}")


def target(finding: Finding) -> str:
    lo, hi = finding.rule.target
    d = finding.rule.decimals
    unit = "°" if finding.rule.unit == "°" else f" {finding.rule.unit}"
    return f"{lo:.{d}f} to {hi:.{d}f}{unit}"


def tone(error: float) -> str:
    return "ok" if error < 10 else "mid" if error < 40 else "bad"


def clock(clip: ClipResult, frame: int) -> str:
    s = clip.track.clip_times[frame]
    return f"{int(s // 60)}:{s % 60:04.1f}"


def _picture(data):
    return base64.b64encode(data).decode() if data else None


def write(clips: list[ClipResult], reference: ClipResult | None, folder: Path,
          reference_name: str = "", make_video: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    faults = corrections(clips)
    mine, theirs = {}, {}
    for clip in clips:
        wanted = {f.rule.key: (f.worst.frame, f.rule.joints) for c, f in faults if c is clip}
        mine[id(clip)] = render.stills(clip, wanted)
    if reference:
        theirs = render.stills(reference, {
            f.rule.key: (f.reference_sample.frame, ()) for c, f in faults
            if c.view == reference.view and f.reference_sample})

    cards = []
    for clip, f in faults:
        low = f.too_low
        bad = [s for s in f.samples if f.rule.error(s.value) > 0]
        same_view = reference is not None and clip.view == reference.view
        cards.append(dict(
            problem=f.rule.low if low else f.rule.high, fix=f.rule.fix_low if low else f.rule.fix_high,
            why=f.rule.why, name=f.rule.name, error=round(f.error), tone=tone(f.error),
            value=show(f, f.value), target=target(f), reference=f.reference is not None and show(f, f.reference),
            outside=len(bad), count=len(f.samples), confidence=f.confidence, view=clip.view,
            when=clock(clip, f.worst.frame), worst=show(f, f.worst.value),
            times=[clock(clip, s.frame) + (f" ({s.side})" if s.side else "") for s in sorted(bad, key=lambda s: s.frame)],
            picture=_picture(mine[id(clip)].get(f.rule.key)),
            reference_picture=_picture(theirs.get(f.rule.key)) if same_view else None,
            reference_shown=show(f, f.reference_sample.value) if f.reference_sample else ""))

    pages = []
    for n, clip in enumerate(clips):
        name = None
        if make_video and len(clip.track.index):
            name = f"annotated_{clip.view}{'' if n == [c.view for c in clips].index(clip.view) else n}.mp4"
            render.annotate(clip, folder / name)
        pages.append(dict(
            view=clip.view, video=name, pulls=len(clip.strokes), coverage=f"{clip.track.coverage:.0%}",
            rows=[dict(name=f.rule.name, value=show(f, f.value), left=show(f, f.side_value("left")),
                       right=show(f, f.side_value("right")), target=target(f),
                       reference=f.reference is not None and show(f, f.reference),
                       error=round(f.error), tone=tone(f.error), confidence=f.confidence)
                  for f in clip.findings]))

    found = {f.rule.key for c in clips for f in c.findings}
    missing = list(dict.fromkeys(r.name for c in clips for r in c.missing if r.key not in found))
    error = overall_error(clips)
    env = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=True)
    html = env.get_template("report.html.j2").render(
        clips=pages, faults=cards, missing=missing, error=error, measured=len(found),
        reference=(reference_name or "the reference swimmer") if reference else None,
        warnings=[f"{c.view.capitalize()} view: {w}" for c in clips for w in c.warnings]
        + ([f"Reference clip: {w}" for w in reference.warnings] if reference else []))
    page = folder / "report.html"
    page.write_text(html, encoding="utf-8")

    (folder / "report.json").write_text(json.dumps(dict(
        overall_error=error,
        clips=[dict(view=c.view, file=c.track.path.name, coverage=c.track.coverage, pulls=len(c.strokes),
                    warnings=c.warnings, not_measured=[r.key for r in c.missing],
                    measurements=[dict(key=f.rule.key, value=f.value, unit=f.rule.unit, target=f.rule.target,
                                       error=f.error, fault_rate=f.fault_rate, confidence=f.confidence,
                                       reference=f.reference,
                                       samples=[dict(time=float(c.track.clip_times[s.frame]), value=float(s.value), side=s.side)
                                                for s in f.samples]) for f in c.findings]) for c in clips],
    ), indent=2), encoding="utf-8")
    return page
