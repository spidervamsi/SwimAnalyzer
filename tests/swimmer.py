"""A simulated swimmer whose faults are known exactly, for checking the measurements."""
import numpy as np

UPPER, FORE, TRUNK, THIGH, SHIN, HALF = 30.0, 28.0, 55.0, 42.0, 40.0, 20.0


def _arm(phase, bend_mid, high_elbow):
    """Hand and elbow from the shoulder: (forward, down). Phase 0 is stretched in front, pi/2 under the shoulder."""
    bend = 172 - (172 - bend_mid) * np.maximum(np.sin(phase), 0) ** 0.7
    e = np.radians(bend)
    reach = np.sqrt(UPPER**2 + FORE**2 - 2 * UPPER * FORE * np.cos(e))
    inside = np.arcsin(np.clip(FORE * np.sin(e) / reach, -1, 1))
    elbow = phase - inside if high_elbow else phase + inside
    pick = lambda a, r: np.stack([r * np.cos(a), r * np.sin(a)], -1)
    return pick(phase, reach), pick(elbow, UPPER)


def make(view, seconds=10, fps=30, rate=40, bend=105, high_elbow=True, leg_drop=3, tilt=5, head=0,
         knee=35, roll=45, hand=1.0, sway=3, spread=0.5, noise=0.6, seed=0):
    """(frames, 17, 3) keypoints. `hand` is 0 at the center line and 1 at the shoulder line."""
    t = np.arange(int(seconds * fps)) / fps
    w = 2 * np.pi * rate / 60
    p = np.zeros((len(t), 17, 3))
    phases = [w * t, w * t + np.pi]
    kick = np.sin(3 * w * t)
    across = np.stack([-kick, kick]) * 12

    if view == "side":
        def put(j, forward, down, base):
            a = np.radians(tilt)
            p[:, j, 0] = base[:, 0] + forward * np.cos(a) + down * np.sin(a)
            p[:, j, 1] = base[:, 1] - forward * np.sin(a) + down * np.cos(a)
        shoulder = np.stack([400 + 100 * t, np.full_like(t, 400)], 1)
        zero = np.zeros_like(t)
        for i in (0, 1):
            put(5 + i, zero, zero, shoulder)
            put(11 + i, zero - TRUNK, zero, shoulder)
            hand_xy, elbow_xy = _arm(phases[i], bend, high_elbow)
            put(7 + i, *elbow_xy.T, shoulder)
            put(9 + i, *hand_xy.T, shoulder)
            hip = p[:, 11 + i, :2].copy()
            d = np.radians(leg_drop)
            flex = np.radians(knee) * (0.5 + 0.5 * np.sin(3 * w * t + np.pi * i))
            thigh = d + flex / 2 + np.radians(8) * np.cos(3 * w * t + np.pi * i)
            put(13 + i, -THIGH * np.cos(thigh), THIGH * np.sin(thigh), hip)
            put(15 + i, -THIGH * np.cos(thigh) - SHIN * np.cos(thigh - flex),
                THIGH * np.sin(thigh) + SHIN * np.sin(thigh - flex), hip)
        for j in (0, 1, 2, 3, 4):
            h = np.radians(head)
            put(j, 22 * np.cos(h) + zero, -22 * np.sin(h) + zero, shoulder)
    elif view == "front":
        angle = np.radians(roll) * np.sin(w * t)
        mid = np.stack([np.full_like(t, 500), np.full_like(t, 400)], 1)
        for i, s in ((0, 1), (1, -1)):  # the swimmer's left is on the viewer's right
            p[:, 5 + i, 0] = mid[:, 0] + s * HALF * np.cos(angle)
            p[:, 5 + i, 1] = mid[:, 1] + s * HALF * np.sin(angle)
            p[:, 11 + i, :2] = p[:, 5 + i, :2] * 0.6 + mid * 0.4
            hand_xy, elbow_xy = _arm(phases[i], bend, True)
            x = mid[:, 0] + s * hand * HALF
            p[:, 9 + i, 0], p[:, 9 + i, 1] = x, mid[:, 1] + hand_xy[:, 1]
            p[:, 7 + i, 0], p[:, 7 + i, 1] = x + s * 12, mid[:, 1] + elbow_xy[:, 1]
            p[:, 13 + i, :2] = p[:, 15 + i, :2] = mid
        p[:, :5, :2] = mid[:, None]
    else:  # bottom or top, swimming to the right
        angle = np.radians(roll) * np.sin(w * t)
        x = 400 + 100 * t
        swing = np.radians(sway) * np.sin(w * t)
        for i, s in ((0, 1), (1, -1)):
            for j, back in ((5, 0), (11, TRUNK)):
                p[:, j + i, 0] = x - back
                p[:, j + i, 1] = 400 + s * HALF * (1 if j == 5 else 0.6) * np.cos(angle)
            hand_xy, _ = _arm(phases[i], bend, True)
            p[:, 9 + i, 0], p[:, 9 + i, 1] = x + hand_xy[:, 0], 400 + s * hand * HALF
            p[:, 7 + i, 0], p[:, 7 + i, 1] = x + hand_xy[:, 0] / 2, 400 + s * 1.4 * HALF
            for j, far in ((13, THIGH), (15, THIGH + SHIN)):
                p[:, j + i, 0] = x - TRUNK - far * np.cos(swing)
                p[:, j + i, 1] = 400 + far * np.sin(swing) + s * spread * HALF * (0.5 + 0.5 * kick)
        p[:, :5, 0], p[:, :5, 1] = x[:, None] + 22, 400
    p[..., :2] *= 2
    p[..., :2] += np.random.default_rng(seed).normal(0, noise * 2, p[..., :2].shape)
    p[..., 2] = 0.9
    return p
