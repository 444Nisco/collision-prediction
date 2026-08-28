"""
Behavioural tests for RiskAnalyzer.

Run:  python -m tests.test_risk        (from the project root)

These use a FakeLane implementing the small slice of the LaneDetector API
that RiskAnalyzer consumes (lane_confidence, ego_left_coeffs,
lateral_offset, classify_point). That keeps the tests deterministic: real
lane geometry varies frame to frame, which would make risk assertions
untestable.

Lane model used here: ego lane spans x in [800, 1120] at every y, so
  offset = (x - 960) / 160
"""

import sys

from src.predictor import Predictor
from src.risk import RiskAnalyzer

W, H, FPS = 1920, 1080, 25.0

_ok = True


def check(name, cond):
    global _ok
    _ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


class FakeLane:
    """Minimal stand-in for LaneDetector."""

    LEFT_X, RIGHT_X = 800.0, 1120.0
    MIN_ASSOC_CONF = 0.35

    def __init__(self, confidence=0.8, geometry=True):
        self.lane_confidence = confidence
        self.ego_left_coeffs = [0, 0, self.LEFT_X] if geometry else None
        self.ego_right_coeffs = [0, 0, self.RIGHT_X] if geometry else None

    def is_contact_observable(self, y2):
        return float(y2) <= H * 0.66

    def lateral_offset(self, x, y):
        if self.ego_left_coeffs is None:
            return None
        centre = (self.LEFT_X + self.RIGHT_X) / 2.0
        return (x - centre) / ((self.RIGHT_X - self.LEFT_X) / 2.0)

    def classify_point(self, x, y):
        off = self.lateral_offset(x, y)
        if off is None:
            return "UNKNOWN"
        return "LEFT LANE" if off < -1 else "RIGHT LANE" if off > 1 else "EGO LANE"


def track(tid, cx, by, lane, box_h=140, conf=0.85, label="car"):
    return {
        "id": tid,
        "xyxy": (int(cx - 60), int(by - box_h), int(cx + 60), int(by)),
        "conf": conf, "label": label, "lane": lane,
    }


def run_scenario(x_start, vx_per_frame, lane_of, frames=25, lane=None,
                 by=600, box_h=140, vy_per_frame=0.0, tid=1, box_growth=0.0):
    """Feed a synthetic straight-line track through Predictor + RiskAnalyzer."""
    lane = lane or FakeLane()
    pred = Predictor()
    risk = RiskAnalyzer(W, H, horizons=pred.HORIZONS)
    last = None
    for i in range(frames):
        t = i / FPS
        cx = x_start + vx_per_frame * i
        cy = by + vy_per_frame * i
        h = box_h + box_growth * i
        tr = track(tid, cx, cy, lane_of(cx), box_h=int(h))
        pred.update(tid, cx, cy, t, tr["lane"])
        preds = {p.track_id: p for p in pred.predict_all(t)}
        last = risk.assess([tr], preds, lane, t)[tid]
    return last


LANE = FakeLane()
lane_of = LANE.classify_point_x = lambda x: LANE.classify_point(x, 600)

print("1. safe LEFT lane vehicle -> LOW")
r = run_scenario(400, 0.0, lane_of)
check(f"   LEFT stationary level={r.risk_level} score={r.risk_score:.2f}", r.risk_level == "LOW")
check(f"   current lane LEFT ({r.current_lane})", r.current_lane == "LEFT LANE")

print("2. safe RIGHT lane vehicle -> LOW")
r = run_scenario(1500, 0.0, lane_of)
check(f"   RIGHT stationary level={r.risk_level} score={r.risk_score:.2f}", r.risk_level == "LOW")

print("3. ego-lane vehicle moving AWAY -> not HIGH")
away = run_scenario(960, -14.0, lane_of)   # drifting out of ego lane leftward
check(f"   level={away.risk_level} score={away.risk_score:.2f}", away.risk_level != "HIGH")
check(f"   predicted lane left ego ({away.predicted_lane})", away.predicted_lane != "EGO LANE")

print("4. ego-lane vehicle approaching (growing + closing) -> elevated")
stay = run_scenario(960, 0.0, lane_of, by=640, box_growth=3.0, vy_per_frame=1.5)
check(f"   score {stay.risk_score:.2f} > away score {away.risk_score:.2f}",
      stay.risk_score > away.risk_score)
check(f"   level={stay.risk_level} is MEDIUM or HIGH", stay.risk_level in ("MEDIUM", "HIGH"))
check("   reason mentions ego lane", "ego lane" in stay.reason)

print("5. RIGHT -> EGO trajectory -> increasing risk")
# Stopped while the vehicle is still in the RIGHT lane but heading toward
# ego: -8 px/frame = -200 px/s, so the 1 s prediction lands inside the lane.
right_in = run_scenario(1400, -8.0, lane_of, frames=15)
right_out = run_scenario(1400, +8.0, lane_of, frames=15)
check(f"   converging {right_in.risk_score:.2f} > diverging {right_out.risk_score:.2f}",
      right_in.risk_score > right_out.risk_score)
check(f"   predicted lane EGO ({right_in.predicted_lane})",
      right_in.predicted_lane == "EGO LANE")
check(f"   transition '{right_in.transition}'", "EGO" in right_in.transition)
check(f"   ttc reported ({right_in.time_to_conflict})", right_in.time_to_conflict is not None)

print("6. LEFT -> EGO trajectory -> increasing risk")
left_in = run_scenario(520, +8.0, lane_of, frames=15)
left_out = run_scenario(520, -8.0, lane_of, frames=15)
check(f"   converging {left_in.risk_score:.2f} > diverging {left_out.risk_score:.2f}",
      left_in.risk_score > left_out.risk_score)
check(f"   predicted lane EGO ({left_in.predicted_lane})",
      left_in.predicted_lane == "EGO LANE")

print("7. brand-new track -> never immediately HIGH")
lane = FakeLane()
pred, risk = Predictor(), RiskAnalyzer(W, H, horizons=Predictor.HORIZONS)
worst = "LOW"
for i in range(3):                      # fewer frames than HIGH_PERSISTENCE
    t = i / FPS
    tr = track(9, 960, 660, "EGO LANE", box_h=300)
    pred.update(9, 960, 660, t, "EGO LANE")
    a = risk.assess([tr], {p.track_id: p for p in pred.predict_all(t)}, lane, t)[9]
    worst = a.risk_level if a.risk_level == "HIGH" else worst
check(f"   no HIGH within 3 frames (got {worst})", worst != "HIGH")

print("8. UNKNOWN lane -> degraded risk confidence, not treated as safe")
unk = run_scenario(960, 0.0, lambda x: "UNKNOWN", lane=FakeLane(confidence=0.2, geometry=False))
known = run_scenario(960, 0.0, lane_of)
check(f"   risk_confidence {unk.risk_confidence:.2f} < known {known.risk_confidence:.2f}",
      unk.risk_confidence < known.risk_confidence)
check(f"   UNKNOWN scores above zero ({unk.risk_score:.2f})", unk.risk_score > 0.05)
check("   reason explains unreliability", "unreliable" in unk.reason or "uncertain" in unk.reason)

print("9. noisy prediction -> reduced prediction confidence")
clean = run_scenario(1400, -16.0, lane_of, tid=21)
lane2 = FakeLane()
pred, risk = Predictor(), RiskAnalyzer(W, H, horizons=Predictor.HORIZONS)
noise = [0, 70, -65, 80, -75, 60, -70, 85, -60, 75, -80, 65, -55, 90, -70,
         60, -85, 70, -60, 80, -75, 55, -90, 65, -70]
noisy = None
for i, n in enumerate(noise):
    t = i / FPS
    cx = 1400 - 16.0 * i + n
    tr = track(22, cx, 600, lane2.classify_point(cx, 600))
    pred.update(22, cx, 600, t, tr["lane"])
    noisy = risk.assess([tr], {p.track_id: p for p in pred.predict_all(t)}, lane2, t)[22]
check(f"   noisy pred_conf {noisy.prediction_confidence:.2f} < "
      f"clean {clean.prediction_confidence:.2f}",
      noisy.prediction_confidence < clean.prediction_confidence)

print("10. persistent dangerous trajectory -> HIGH")
lane = FakeLane(confidence=0.9)
pred, risk = Predictor(), RiskAnalyzer(W, H, horizons=Predictor.HORIZONS)
final = None
for i in range(40):
    t = i / FPS
    cy = 600 + 2.0 * i
    h = 200 + 6.0 * i
    tr = track(31, 960, cy, "EGO LANE", box_h=int(h))
    pred.update(31, 960, cy, t, "EGO LANE")
    final = risk.assess([tr], {p.track_id: p for p in pred.predict_all(t)}, lane, t)[31]
check(f"   sustained ego-lane conflict -> HIGH (got {final.risk_level} "
      f"{final.risk_score:.2f})", final.risk_level == "HIGH")

print("11. hysteresis prevents flicker")
lane = FakeLane(confidence=0.9)
pred, risk = Predictor(), RiskAnalyzer(W, H, horizons=Predictor.HORIZONS)
levels = []
for i in range(60):
    t = i / FPS
    # Sustained conflict, but with a single-frame dropout at frame 45 that
    # a non-hysteretic implementation would turn into a level flicker.
    dropout = (i == 45)
    cy = 600 + 2.0 * i
    h = 200 + 6.0 * i
    lane_lbl = "LEFT LANE" if dropout else "EGO LANE"
    tr = track(41, 960, cy, lane_lbl, box_h=int(h))
    pred.update(41, 960, cy, t, lane_lbl)
    a = risk.assess([tr], {p.track_id: p for p in pred.predict_all(t)}, lane, t)[41]
    levels.append(a.risk_level)
transitions = sum(1 for i in range(1, len(levels)) if levels[i] != levels[i - 1])
check(f"   level changes are few ({transitions} transitions in 60 frames)", transitions <= 3)
check(f"   no HIGH->LOW single-frame flip",
      not any(levels[i - 1] == "HIGH" and levels[i] == "LOW" for i in range(1, len(levels))))

print("12. score always within 0..1 across many random-ish inputs")
import random
random.seed(0)
lane = FakeLane()
pred, risk = Predictor(), RiskAnalyzer(W, H, horizons=Predictor.HORIZONS)
in_range = True
for i in range(300):
    t = i / FPS
    cx = random.uniform(-200, 2200)
    cy = random.uniform(300, 1080)
    h = random.uniform(10, 900)
    tid = random.choice([1, 2, 3])
    tr = track(tid, cx, cy, lane.classify_point(cx, cy), box_h=int(h))
    pred.update(tid, cx, cy, t, tr["lane"])
    for a in risk.assess([tr], {p.track_id: p for p in pred.predict_all(t)}, lane, t).values():
        in_range &= 0.0 <= a.risk_score <= 1.0 and 0.0 <= a.risk_confidence <= 1.0
check("   all scores and confidences in [0,1]", in_range)

print("13. stale/removed tracks are forgotten (no unbounded growth)")
lane = FakeLane()
risk = RiskAnalyzer(W, H)
for i in range(50):
    risk.assess([track(i, 960, 600, "EGO LANE")], {}, lane, i / FPS)
check(f"   internal state pruned to current tracks ({len(risk._states)})",
      len(risk._states) == 1)

print("14. untracked detections (id=-1) are ignored")
out = risk.assess([track(-1, 960, 600, "EGO LANE")], {}, FakeLane(), 1.0)
check("   id=-1 produces no assessment", out == {})

print("\nRESULT:", "ALL PASSED" if _ok else "FAILURES PRESENT")
sys.exit(0 if _ok else 1)
