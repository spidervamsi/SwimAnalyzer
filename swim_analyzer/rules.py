"""What good freestyle looks like, and what to say when a swimmer is outside it.

This is the file to edit to tune the coaching. Each rule has a target range and two limits.
Inside the range the error is 0%. It rises in a straight line to 100% at the limit.

`basis` says where the range comes from: "research" ranges are set around published
measurements; "coaching" ranges are rules of thumb that no study here validates.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    key: str
    name: str
    unit: str
    target: tuple[float, float]
    limits: tuple[float, float]
    weight: float
    joints: tuple[int, ...]
    low: str          # what is wrong when below target
    high: str
    fix_low: str
    fix_high: str
    why: str
    basis: str = "coaching"
    decimals: int = 0

    def error(self, value: float) -> float:
        """0-100: how far outside the target range a value is."""
        lo, hi = self.target
        if value < lo:
            return min(100.0, 100 * (lo - value) / (lo - self.limits[0]))
        if value > hi:
            return min(100.0, 100 * (value - hi) / (self.limits[1] - hi))
        return 0.0


ARMS, LEGS = (5, 6, 7, 8, 9, 10), (11, 12, 13, 14, 15, 16)

RULES = {r.key: r for r in [
    Rule("elbow_pull", "Elbow bend in mid-pull", "°", (90, 125), (55, 170), 1.5, ARMS,
         "Elbow is bent too much as the hand passes under the shoulder",
         "Arm is too straight as the hand passes under the shoulder",
         "Keep the hand a little further from your body. Drill: fist swimming, 4 x 25.",
         "Bend the elbow to roughly a right angle so the forearm pushes water straight back. "
         "Drill: single-arm freestyle with a pause at the catch, 4 x 25 each arm.",
         "The forearm and hand are your paddle; a bend near 105° lets you press water backwards.",
         "research"),
    Rule("catch", "High-elbow catch", "°", (20, 90), (-15, 130), 1.5, ARMS,
         "Elbow drops at the start of the pull, so the hand slips instead of gripping water",
         "Forearm folds under very early",
         "After entry, tip the fingertips down while the elbow stays near the surface. "
         "Drill: front scull, then 6 catch-up strokes, 4 x 25.",
         "Extend fully before you start the catch. Drill: catch-up freestyle, 4 x 25.",
         "Shows how much steeper the forearm is than the upper arm early in the pull."),
    Rule("leg_drop", "Leg drop", "°", (-8, 12), (-35, 35), 1.5, LEGS,
         "Legs ride higher than your trunk and the back is arched",
         "Legs hang below the line of your body",
         "Lightly brace the stomach and keep the kick just under the surface.",
         "Press the chest down slightly, look at the bottom and kick from the hip. "
         "Drill: superman glide, then 6-kick switch, 4 x 25.",
         "Legs out of line with the trunk add drag; sinking legs are the most common case."),
    Rule("body_tilt", "Body tilt in the water", "°", (-6, 14), (-30, 38), 0.7, (5, 6, 11, 12),
         "Body points downhill, head lower than hips",
         "Hips sit well below the shoulders",
         "Reach forward rather than down as the hand enters.",
         "Lower the head and lean on the chest to float the hips. Drill: pull buoy, then without, 4 x 50.",
         "Measured against the horizon, so a tilted camera shifts it."),
    Rule("head", "Head position", "°", (-30, 18), (-70, 55), 1.0, (0, 3, 4, 5, 6),
         "Chin is tucked and the head is buried",
         "Head is lifted, which pushes the hips down",
         "Look down and slightly forward, water line at the crown.",
         "Look at the bottom of the pool; to breathe, roll with one goggle in the water. "
         "Drill: side kick with the head resting on the arm, 4 x 25.",
         "The angle from shoulders to head compared with the line of the trunk."),
    Rule("knee_bend", "Knee bend in the kick", "°", (10, 65), (-20, 115), 1.0, LEGS,
         "Legs are rigid in the kick",
         "Kick comes from the knees, like pedalling a bicycle",
         "Let the knee and ankle stay loose. Drill: vertical kicking, 6 x 20 seconds.",
         "Kick from the hip with long, relaxed legs. Drill: kick on your back, knees under the surface, 4 x 25.",
         "A big knee bend pushes the thigh into the flow and slows you."),
    Rule("kick_size", "Kick size", "x trunk", (0.2, 0.9), (0, 1.7), 0.7, LEGS,
         "Kick is very small or missing",
         "Kick is too large",
         "Keep a light, steady kick to balance the body.",
         "Keep the feet inside the shadow of your body. Drill: fast, small kicks with fins, 4 x 25.",
         "Vertical gap between the ankles compared with shoulder-to-hip length.", decimals=2),
    Rule("crossover", "Hand line in front", "x half-shoulder", (0.35, 1.7), (-0.8, 3.0), 1.5, ARMS,
         "Hand crosses towards or over the center line in front of the head",
         "Hand enters too wide",
         "Enter in line with the shoulder; imagine swimming on train tracks. "
         "Drill: catch-up holding a kickboard at its two edges, 4 x 25.",
         "Bring the entry in until it lines up with the shoulder.",
         "0 is the center line and 1 is in line with the shoulder. Crossing makes the body snake and loads the shoulder.",
         decimals=2),
    Rule("roll", "Body roll", "°", (30, 62), (0, 90), 1.2, (5, 6, 11, 12),
         "Swimming flat, with little rotation",
         "Rolling too far",
         "Turn the shoulders and hips together with each reach. Drill: 6 kicks on the side, 3 strokes, switch.",
         "Stop the roll once the shoulder clears the water; keep one goggle in when you breathe.",
         "Peak shoulder roll to each side. Competitive swimmers average about 32-46° through a stroke and peak around 54-62° in sprints.",
         "research"),
    Rule("snaking", "Side-to-side sway", "°", (0, 9), (-1, 30), 1.0, (5, 6, 11, 12, 15, 16),
         "", "Hips and legs swing from side to side",
         "", "Usually caused by a hand crossing over or a lifted head at the breath, so fix those first. "
         "Drill: swim along the black line and watch it.",
         "Angle between the trunk and the legs seen from above or below."),
    Rule("scissor", "Leg spread", "x shoulder", (0, 1.0), (-1, 2.4), 1.0, LEGS,
         "", "Legs split apart in a scissor kick",
         "", "Keep the big toes almost brushing. It often happens at the breath, so breathe with less head lift. "
         "Drill: swim with a loose band at the ankles, 4 x 25.",
         "Sideways gap between the ankles compared with shoulder width.", decimals=2),
    Rule("stroke_rate", "Stroke rate", "cycles/min", (25, 60), (10, 90), 0.4, ARMS,
         "Turnover is slow, probably with a long glide",
         "Turnover is very fast",
         "Start the next catch sooner. Drill: tempo trainer, raise the rate 2 cycles per set.",
         "Lengthen each stroke. Drill: count strokes per length and take one off.",
         "One cycle is a left and a right stroke. The best rate depends on speed: "
         "one study of competitive swimmers measured 34 at 83% effort and 52 at full speed.", "research"),
]}

# Which rules each camera angle can measure.
# Elbow bend is left out from above and below: the forearm points at the camera in mid-pull.
VIEWS = {
    "side": ["elbow_pull", "catch", "leg_drop", "body_tilt", "head", "knee_bend", "kick_size", "stroke_rate"],
    "front": ["crossover", "roll", "elbow_pull", "stroke_rate"],
    "bottom": ["crossover", "roll", "snaking", "scissor", "stroke_rate"],
    "top": ["crossover", "roll", "snaking", "scissor", "stroke_rate"],
}
