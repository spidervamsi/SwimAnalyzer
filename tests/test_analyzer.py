from pathlib import Path

import numpy as np
import pytest

from swim_analyzer.analyze import add_reference, corrections, evaluate, overall_error
from swim_analyzer.clean import clean
from swim_analyzer.pose import PoseTrack, unrotate
from swim_analyzer.report import timeline
from swim_analyzer.rules import RULES, VIEWS
from tests.swimmer import make


def result(view, points=None, **faults):
    points = make(view, **faults) if points is None else points
    n = np.arange(len(points))
    return evaluate(PoseTrack(Path("x.mp4"), n / 30, n / 30, n, points, 3000, 1600, 1), view)


def values(clip):
    return {f.rule.key: f.value for f in clip.findings}


@pytest.mark.parametrize("view", VIEWS)
def test_good_swimmer_has_little_error(view):
    clip = result(view)
    assert not clip.missing
    assert overall_error([clip]) < 6, values(clip)
    assert not corrections([clip]), values(clip)


@pytest.mark.parametrize("view,key,faults,expected,within", [
    ("side", "elbow_pull", dict(bend=160), 160, 6),
    ("side", "elbow_pull", dict(bend=105), 105, 6),
    ("side", "leg_drop", dict(leg_drop=28), 28, 5),
    ("side", "body_tilt", dict(tilt=25), 25, 3),
    ("side", "head", dict(head=45), 45, 4),
    ("side", "knee_bend", dict(knee=100), 100, 12),
    ("side", "stroke_rate", dict(rate=70), 70, 4),
    ("side", "stroke_rate", dict(rate=20, seconds=16), 20, 2),
    ("front", "crossover", dict(hand=-0.4), -0.4, 0.2),
    ("front", "roll", dict(roll=12), 12, 4),
    ("front", "roll", dict(roll=45), 45, 5),
    ("bottom", "crossover", dict(hand=-0.4), -0.4, 0.2),
    ("bottom", "crossover", dict(hand=2.4), 2.4, 0.3),
    ("bottom", "snaking", dict(sway=20), 20, 4),
    ("bottom", "scissor", dict(spread=2.2), 2.2, 0.3),
])
def test_recovers_known_value(view, key, faults, expected, within):
    assert values(result(view, **faults))[key] == pytest.approx(expected, abs=within)


@pytest.mark.parametrize("view,key,faults,low", [
    ("side", "catch", dict(high_elbow=False), True),
    ("side", "elbow_pull", dict(bend=165), False),
    ("side", "leg_drop", dict(leg_drop=32), False),
    ("front", "crossover", dict(hand=-0.6), True),
    ("bottom", "scissor", dict(spread=2.4), False),
])
def test_fault_is_reported_first(view, key, faults, low):
    _, top = corrections([result(view, **faults)])[0]
    assert (top.rule.key, top.too_low) == (key, low)


def test_swimming_left_gives_the_same_answers():
    right = make("side", leg_drop=20)
    left = right.copy()
    left[..., 0] = 3000 - left[..., 0]
    a, b = values(result("side", right)), values(result("side", left))
    for key in a:
        assert a[key] == pytest.approx(b[key], abs=0.5 if RULES[key].decimals == 0 else 0.05)


def test_survives_left_right_label_flips():
    points = make("side", bend=105)
    rng = np.random.default_rng(1)
    for t in np.flatnonzero(rng.random(len(points)) < 0.15):
        points[t] = points[t][[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
    found = values(result("side", points))
    assert found["elbow_pull"] == pytest.approx(105, abs=10)
    assert found["stroke_rate"] == pytest.approx(40, abs=4)


def test_hidden_joints_are_not_guessed():
    points = make("side")
    points[:, 9:11, 2] = 0.05
    clip = result("side", points)
    assert "elbow_pull" in {r.key for r in clip.missing}


def test_empty_clip_is_reported_not_scored():
    clip = result("side", np.full((60, 17, 3), np.nan))
    assert overall_error([clip]) is None and clip.warnings


def test_reference_only_matches_its_own_view():
    mine, front, pro = result("side", bend=150), result("front"), result("side", bend=105)
    add_reference([mine, front], pro)
    assert next(f for f in mine.findings if f.rule.key == "elbow_pull").reference == pytest.approx(105, abs=6)
    assert all(f.reference is None for f in front.findings)


def test_long_gaps_stay_empty():
    points = make("side")
    points[100:130] = np.nan
    assert np.isnan(clean(points, 30)[105:125]).all()


@pytest.mark.parametrize("turns", range(4))
def test_unrotate(turns):
    image = np.zeros((40, 70))
    image[11, 23] = 1
    y, x = np.argwhere(np.rot90(image, turns))[0]
    assert tuple(unrotate(np.array([x, y], float), turns, 70, 40)) == (23, 11)


def test_error_scale():
    rule = RULES["elbow_pull"]
    assert rule.error(100) == 0 and rule.error(170) == 100 and rule.error(300) == 100
    assert rule.error(147.5) == pytest.approx(50)


def test_tracking_slips_are_not_faults():
    points = make("side", knee=35)
    rng = np.random.default_rng(2)
    for t in np.flatnonzero(rng.random(len(points)) < 0.2):
        points[t, 15:17, :2] = points[t, 11:13, :2] + 5  # ankles jump to the hips
    clip = result("side", points)
    assert max(s.value for f in clip.findings if f.rule.key == "knee_bend" for s in f.samples) < 65


def test_backstroke_is_flagged():
    points = make("side")
    assert not result("side", points).warnings
    # Face up: mirror each leg about the hip.
    flipped = points.copy()
    for leg in (0, 1):
        for j in (13 + leg, 15 + leg):
            flipped[:, j, 1] = 2 * flipped[:, 11 + leg, 1] - flipped[:, j, 1]
    clip = result("side", flipped)
    assert any("on the back" in w for w in clip.warnings)
    assert overall_error([clip]) is None and not corrections([clip])


def _slip(points, share, change):
    """Spoil runs of frames, as a tracker does when it locks on to the wrong limbs."""
    points = points.copy()
    for start in range(0, len(points), 20):
        run = slice(start, start + int(20 * share))
        change(points, run)
    return points


def _legs_on_arms(points, run):
    points[run, 13:17, :2] = points[run, 7:11, :2]


def _shoulders_on_end(points, run):
    middle = points[run, 5:7, :2].mean(1)
    points[run, 5, :2], points[run, 6, :2] = middle + [0, 40], middle - [0, 40]


@pytest.mark.parametrize("view,change", [
    ("side", _legs_on_arms), ("bottom", _legs_on_arms), ("front", _shoulders_on_end)])
def test_wrong_limbs_are_not_scored(view, change):
    clip = result(view, _slip(make(view), 0.6, change))
    assert not clip.scored and not clip.findings
    assert overall_error([clip]) is None and not corrections([clip])
    assert any("did not match" in w for w in clip.warnings)


def test_short_slips_are_left_out_but_the_clip_is_scored():
    clip = result("side", _slip(make("side"), 0.1, _legs_on_arms))
    assert clip.scored and overall_error([clip]) < 10, values(clip)


def test_swimmer_rarely_found_is_not_scored():
    points = make("side")
    points[100:] = np.nan
    clip = result("side", points)
    assert overall_error([clip]) is None and "only 33%" in clip.warnings[0]


@pytest.mark.parametrize("faults", [
    dict(knee=110, leg_drop=32), dict(tilt=30, head=50), dict(bend=165), dict(noise=3)])
def test_bad_technique_is_not_mistaken_for_bad_tracking(faults):
    assert result("side", **faults).scored


def test_no_arm_pull_is_not_scored():
    points = make("side")
    points[:, 7:11] = points[:1, 7:11] - points[:1, 5:6] + points[:, 5:6]  # arms held still, as in a glide
    points[..., 2] = 0.9
    clip = result("side", points)
    assert overall_error([clip]) is None and "No freestyle arm pull" in clip.warnings[0]


def test_unscored_reference_is_not_compared():
    mine = result("side")
    add_reference([mine], result("side", _slip(make("side"), 0.6, _legs_on_arms)))
    assert all(f.reference is None for f in mine.findings)


@pytest.mark.parametrize("view", ["front", "bottom", "top"])
def test_body_flips_do_not_mix_up_the_arms(view):
    """Seen from these views the tracker takes back for chest and swaps every left and right label."""
    points = make(view, hand=1.0)
    flipped = points.copy()
    rng = np.random.default_rng(3)
    for t in np.flatnonzero(rng.random(len(points)) < 0.4):
        flipped[t] = flipped[t][[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
    clean_values, found = values(result(view, points)), values(result(view, flipped))
    for key in clean_values:
        assert found[key] == pytest.approx(clean_values[key], abs=0.01), key


def test_timeline_covers_every_measurement_in_the_clip():
    clip = result("side", bend=150)
    finding = next(f for f in clip.findings if f.rule.key == "elbow_pull")
    line = timeline(clip, finding)
    assert len(line["dots"]) == len(finding.samples) and all(d["out"] for d in line["dots"])
    xs = [d["x"] for d in line["dots"]]
    assert min(xs) < 200 and max(xs) > 480 and all(46 <= x <= 626 for x in xs)


def test_fault_on_one_arm_is_not_hidden_by_the_other():
    points, wrong = make("bottom", hand=1.0), make("bottom", hand=0.0)
    points[:, 9] = wrong[:, 9]  # only the left hand reaches to the center line
    found = [f for _, f in corrections([result("bottom", points)]) if f.rule.key == "crossover"]
    assert found and found[0].too_low and found[0].side in ("", "left")
    assert all(s.side == "left" for s in found[0].samples if found[0].rule.error(s.value) > 0)
