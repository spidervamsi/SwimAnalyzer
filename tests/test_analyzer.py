from pathlib import Path

import numpy as np
import pytest

from swim_analyzer.analyze import add_reference, corrections, evaluate, overall_error
from swim_analyzer.clean import clean
from swim_analyzer.pose import PoseTrack, unrotate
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
