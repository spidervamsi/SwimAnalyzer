"""Writes the HTML report and a JSON copy of the numbers."""
from __future__ import annotations

import base64
import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from . import render
from .analyze import ClipResult, Finding, corrections, overall_error


EMBED_LIMIT = 40_000_000  # bytes of video to carry inside the page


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


def headline(finding: Finding) -> str:
    text = finding.rule.low if finding.too_low else finding.rule.high
    return f"{finding.side.capitalize()} side: {text[0].lower()}{text[1:]}" if finding.side else text


def tone(error: float) -> str:
    return "ok" if error < 10 else "mid" if error < 40 else "bad"


def clock(clip: ClipResult, frame: int) -> str:
    s = clip.track.clip_times[frame]
    return f"{int(s // 60)}:{s % 60:04.1f}"


def _picture(data):
    return base64.b64encode(data).decode() if data else None


def timeline(clip: ClipResult, finding: Finding) -> dict:
    """One measurement through the whole clip, as positions in a 640 x 120 drawing."""
    left, right, top, bottom = 46, 626, 12, 96
    begin, end = float(clip.track.clip_times[0]), float(clip.track.clip_times[-1])
    values, (lo, hi) = [s.value for s in finding.samples], finding.rule.target
    low, high = min(*values, lo), max(*values, hi)
    margin = (high - low) * 0.1 or 1
    low, high = low - margin, high + margin

    def x(time):
        return round(left + (right - left) * (time - begin) / max(end - begin, 0.1), 1)

    def y(value):
        return round(bottom - (bottom - top) * (value - low) / (high - low), 1)

    step = next(s for s in (1, 2, 5, 10, 30, 60, 300, 1e9) if (end - begin) / s <= 9)
    ticks = [step * k for k in range(int(begin // step), int(end // step) + 1) if step * k >= begin]
    d = finding.rule.decimals
    return dict(
        name=finding.rule.name, unit=finding.rule.unit, target=target(finding),
        band=(y(hi), round(y(lo) - y(hi), 1)), marks=[(y(hi), f"{hi:.{d}f}"), (y(lo), f"{lo:.{d}f}")],
        ticks=[(x(t), f"{int(t // 60)}:{int(t % 60):02d}") for t in ticks],
        dots=[dict(x=x(float(clip.track.clip_times[s.frame])), y=y(s.value), out=finding.rule.error(s.value) > 0,
                   side=s.side[:1].upper(), text=f"{clock(clip, s.frame)} {s.side} {show(finding, s.value)}".replace("  ", " "))
              for s in finding.samples])


def pull_by_pull(clip: ClipResult) -> list[dict]:
    """Every arm pull in the clip, with the picture and measurements that belong to it."""
    sides, out, before = ("left", "right"), [], {}
    for frame, arm in clip.strokes:
        since, before[arm] = before.get(arm, -1), frame
        own = [(f, s) for f in clip.findings for s in f.samples
               if s.side == sides[arm] and since < s.frame <= frame and f.rule.key != "knee_bend"]
        shown = next((s.frame for f, s in own if f.rule.key in ("crossover", "elbow_pull")), frame)
        out.append(dict(frame=shown, when=clock(clip, frame), side=sides[arm], values=[
            dict(name=f.rule.name, value=show(f, s.value), out=f.rule.error(s.value) > 0) for f, s in own]))
    pictures = render.stills(clip, {n: (p["frame"], ()) for n, p in enumerate(out)})
    for n, p in enumerate(out):
        p["picture"] = _picture(pictures.get(n))
    return out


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
            problem=headline(f), fix=f.rule.fix_low if low else f.rule.fix_high,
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
        name = source = None
        if make_video and len(clip.track.index):
            name = f"annotated_{clip.view}{'' if n == [c.view for c in clips].index(clip.view) else n}.mp4"
            render.annotate(clip, folder / name)
            data = (folder / name).read_bytes()
            # Inside the page, so the report still plays when it is moved or sent on its own.
            source = f"data:video/mp4;base64,{_picture(data)}" if len(data) < EMBED_LIMIT else name
        pages.append(dict(
            view=clip.view, video=source, pulls=len(clip.strokes),
            begin=clock(clip, 0) if len(clip.track.index) else "", end=clock(clip, -1) if len(clip.track.index) else "",
            timelines=[timeline(clip, f) for f in clip.findings] if clip.scored else [],
            strokes=pull_by_pull(clip) if clip.scored else [], coverage=f"{clip.track.coverage:.0%}",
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
