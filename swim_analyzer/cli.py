"""Command line entry point."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import video
from .analyze import add_reference, analyze_clip, corrections, overall_error
from .pose import MODELS
from .report import show, target, write
from .rules import VIEWS

CACHE = Path(".cache")


def _seconds(text: str) -> float:
    """Accepts 75, 75.5 or 1:15."""
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def _progress(name):
    def update(done):
        if sys.stderr.isatty():
            print(f"\r{name}: {done:4.0%}", end="" if done < 1 else "\n", file=sys.stderr, flush=True)
    return update


def run(views: dict[str, str], out: Path, reference: str | None = None, reference_view: str | None = None,
        start=0.0, end=None, speed=1.0, ref_start=0.0, ref_end=None, ref_speed=1.0,
        quality="balanced", make_video=True, progress=_progress):
    """Analyze one clip per camera angle, optionally against a reference. Returns (clips, report path)."""
    if not views:
        raise ValueError("Give at least one video")
    if reference and not reference_view:
        if len(views) > 1:
            raise ValueError("Say which angle the reference was filmed from")
        reference_view = next(iter(views))
    if reference and reference_view not in views:
        raise ValueError(f"The reference is a {reference_view} view, but you gave no {reference_view} video to compare")
    clips = [analyze_clip(video.fetch(source, CACHE / "downloads"), view, start, end, speed, quality,
                          CACHE / "poses", progress(f"{view} view")) for view, source in views.items()]
    pro = None
    if reference:
        pro = analyze_clip(video.fetch(reference, CACHE / "downloads"), reference_view, ref_start, ref_end,
                           ref_speed, quality, CACHE / "poses", progress("reference"))
        add_reference(clips, pro)
    return clips, write(clips, pro, out, make_video=make_video)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="swim-analyzer", description="Find what to correct in freestyle swimming video.")
    for view in VIEWS:
        parser.add_argument(f"--{view}", metavar="VIDEO", help=f"{view} view: file or link")
    parser.add_argument("--start", type=_seconds, default=0.0, help="start time in your video(s), e.g. 5 or 1:05")
    parser.add_argument("--end", type=_seconds)
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed; 0.25 for 4x slow motion")
    parser.add_argument("--reference", metavar="VIDEO", help="file or YouTube link of a swimmer to compare with")
    parser.add_argument("--reference-view", choices=VIEWS)
    parser.add_argument("--ref-start", type=_seconds, default=0.0)
    parser.add_argument("--ref-end", type=_seconds)
    parser.add_argument("--ref-speed", type=float, default=1.0)
    parser.add_argument("--quality", choices=MODELS, default="balanced", help="fast, balanced or best (slowest)")
    parser.add_argument("--no-video", action="store_true", help="skip the annotated video")
    parser.add_argument("--out", type=Path, default=Path("results"))
    a = parser.parse_args(argv)
    views = {v: getattr(a, v) for v in VIEWS if getattr(a, v)}
    if not views:
        parser.error("give at least one of --side, --front, --bottom, --top")
    try:
        clips, page = run(views, a.out, a.reference, a.reference_view, a.start, a.end, a.speed,
                          a.ref_start, a.ref_end, a.ref_speed, a.quality, not a.no_video)
    except (ValueError, FileNotFoundError) as problem:
        parser.exit(1, f"{problem}\n")

    error = overall_error(clips)
    print("\nNot scored\n" if error is None else f"\nOverall technique error: {error:.0f}%\n")
    for n, (clip, f) in enumerate(corrections(clips), 1):
        print(f"{n}. {f.rule.low if f.too_low else f.rule.high}")
        print(f"   {f.rule.name}: {show(f, f.value)}, target {target(f)}, "
              f"outside it {f.fault_rate:.0%} of the time. Error {f.error:.0f}% "
              f"({clip.view} view, {f.confidence} confidence)")
        print(f"   {f.rule.fix_low if f.too_low else f.rule.fix_high}\n")
    for clip in clips:
        for w in clip.warnings:
            print(f"Note, {clip.view} view: {w}")
    print(f"Report: {page}")
