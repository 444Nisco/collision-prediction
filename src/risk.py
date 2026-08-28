"""
Image-space collision risk assessment.

    Detector (class, conf, box)  ┐
    ByteTrack (id)               │
    LaneDetector (ego geometry)  ├─> RiskAnalyzer -> RiskAssessment per track
    Predictor (vx, vy, horizons) ┘

WHAT THIS IS NOT
----------------
This module produces a COLLISION RISK SCORE and a PREDICTED TIME-TO-CONFLICT.
It does NOT produce a collision probability, and the time-to-conflict is NOT
a physically accurate TTC.

The reason is a hard information limit, not an implementation shortcut: the
pipeline has a single uncalibrated camera and no depth estimate. Pixel
motion therefore cannot be converted to metres per second -- a distant
vehicle closing fast produces less pixel motion than a nearby vehicle
drifting slowly. Everything below is a relative, image-space heuristic for
ranking which tracked objects deserve attention. The weights are engineering
judgement chosen to behave sensibly on this footage; they are NOT
scientifically calibrated and no claim of physical accuracy is made.

DESIGN NOTES
------------
* Factors are computed independently and combined by a transparent weighted
  sum, so any score can be explained by inspecting its parts.
* Factors that cannot be computed (no lane geometry, no velocity yet) are
  EXCLUDED from both numerator and denominator rather than treated as zero.
  Scoring an unknown as "safe" is the failure mode that matters here.
* Risk LEVEL is separate from risk SCORE, and is smoothed with hysteresis
  plus a persistence requirement so a warning cannot flicker on one noisy
  frame.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

EGO = "EGO LANE"
LEFT = "LEFT LANE"
RIGHT = "RIGHT LANE"
UNKNOWN = "UNKNOWN"


@dataclass
class RiskAssessment:
    track_id: int
    risk_score: float                    # 0..1, smoothed
    risk_level: str                      # LOW | MEDIUM | HIGH
    time_to_conflict: Optional[float]    # seconds, or None if no conflict found
    current_lane: str
    predicted_lane: str
    lane_conflict: bool
    prediction_confidence: float
    risk_confidence: float               # how much to trust this assessment
    reason: str
    raw_score: float = 0.0               # pre-smoothing, for debugging
    factors: Dict[str, float] = field(default_factory=dict)

    @property
    def transition(self) -> str:
        """Compact 'RIGHT -> EGO' style label for the overlay."""
        cur = self.current_lane.replace(" LANE", "")
        nxt = self.predicted_lane.replace(" LANE", "")
        return cur if cur == nxt else f"{cur} -> {nxt}"


class _RiskState:
    __slots__ = ("score_ema", "high_frames", "level", "heights", "last_t", "offsets")

    def __init__(self):
        self.score_ema: Optional[float] = None
        self.high_frames: int = 0
        self.level: str = "LOW"
        self.heights: deque = deque(maxlen=8)   # (t, box_height)
        self.offsets: deque = deque(maxlen=8)   # (t, lateral_offset)
        self.last_t: float = -1e9


class RiskAnalyzer:
    """Explainable, image-space relative collision risk."""

    # ---------------------------------------------------------------
    # FACTOR WEIGHTS  (sum to 1.0; renormalised when factors are absent)
    # Engineering judgement, not calibration. Rationale for the ordering:
    # where the object IS and where it is GOING dominate; how big it looks
    # is deliberately weak because apparent size is the least trustworthy
    # signal without depth.
    # ---------------------------------------------------------------
    W_LANE_CONFLICT = 0.26      # is it in our lane right now
    W_TRAJECTORY = 0.24         # do predicted positions sit in our lane
    W_TIME_TO_CONFLICT = 0.20   # how soon
    W_CONVERGENCE = 0.12        # is it moving toward our lane centre
    W_PROXIMITY = 0.10          # how close it looks (image space only)
    W_PRED_CONFIDENCE = 0.05    # do we trust the motion estimate
    W_PERSISTENCE = 0.03        # has this been true for a while

    # ---------------------------------------------------------------
    # LEVEL THRESHOLDS (configurable)
    # ---------------------------------------------------------------
    MEDIUM_THRESHOLD = 0.35
    HIGH_THRESHOLD = 0.65
    HYSTERESIS = 0.07           # must fall this far below to downgrade
    HIGH_PERSISTENCE_FRAMES = 3  # consecutive frames before HIGH is shown

    # ---------------------------------------------------------------
    # LANE-CONFLICT BASELINES
    # UNKNOWN is deliberately well above LEFT/RIGHT: an object we cannot
    # place is not an object we know to be safe.
    # ---------------------------------------------------------------
    LANE_BASELINE = {EGO: 1.00, UNKNOWN: 0.45, LEFT: 0.15, RIGHT: 0.15}

    # ---------------------------------------------------------------
    # TIME-TO-CONFLICT URGENCY (seconds -> urgency). Configurable.
    # ---------------------------------------------------------------
    TTC_URGENCY = ((0.5, 1.00), (1.0, 0.80), (2.0, 0.55), (3.0, 0.30))

    # ---------------------------------------------------------------
    # PERCEPTION GATING
    # ---------------------------------------------------------------
    MIN_LANE_TRUST = 0.35       # below this, lane geometry is not trusted
    LANE_LOST_SCORE_CAP = 0.64  # keeps "lane lost" out of HIGH ...
    OVERWHELMING_PROXIMITY = 0.85  # ... unless proximity is overwhelming

    # A track with no velocity estimate yet cannot be shown as HIGH. Without
    # this, renormalising over the surviving factors makes "is in the ego
    # lane" worth ~59% of the score on its own, so a vehicle seen for three
    # frames -- which may be receding -- would trigger a HIGH warning.
    NO_PREDICTION_SCORE_CAP = 0.64

    # ---------------------------------------------------------------
    # PROXIMITY SCALING (image space, NOT distance)
    # ---------------------------------------------------------------
    REF_BOX_HEIGHT_FRAC = 0.35  # box this tall relative to frame -> 1.0
    REF_GROWTH_PER_SEC = 0.25   # height fraction growth/s -> 1.0

    SCORE_ALPHA = 0.45          # EMA on the score (anti-flicker)

    # Only road users can be in a driving conflict with us. COCO also yields
    # traffic lights and signs, which sit high in the frame and back-project
    # into the ego lane, producing confident nonsense warnings.
    # NOTE: this is a road-user/not-a-road-user distinction. It does NOT rank
    # vehicle types against each other -- a truck is not treated as more
    # dangerous than a car.
    ROAD_USER_CLASSES = frozenset({
        "car", "truck", "bus", "motorcycle", "bicycle", "person",
    })

    def __init__(self, frame_width, frame_height, horizons=(0.5, 1.0, 1.5, 2.0, 3.0)):
        self.width = frame_width
        self.height = frame_height
        self.horizons = tuple(sorted(horizons))
        self._states: Dict[int, _RiskState] = {}

    # =====================================================================
    # MAIN ENTRY POINT
    # =====================================================================

    def assess(self, tracks, predictions, lane_detector, timestamp) -> Dict[int, RiskAssessment]:
        """
        `tracks`      : list of dicts with 'id', 'xyxy', 'conf', 'label', 'lane'
        `predictions` : {track_id: Prediction} from Predictor.predict_all()
        """
        lane_conf = float(lane_detector.lane_confidence)
        lane_trusted = lane_conf >= self.MIN_LANE_TRUST

        out: Dict[int, RiskAssessment] = {}
        seen = set()

        for t in tracks:
            tid = int(t["id"])
            if tid < 0:
                continue            # untracked detection: no identity, no history
            if str(t.get("label", "")).lower() not in self.ROAD_USER_CLASSES:
                continue            # traffic light, sign, etc: not a driving conflict
            seen.add(tid)
            state = self._states.setdefault(tid, _RiskState())
            out[tid] = self._assess_one(
                t, predictions.get(tid), lane_detector, lane_conf, lane_trusted,
                state, timestamp,
            )

        self._prune(seen)
        return out

    def _prune(self, seen):
        """Forget tracks that are no longer present (handles stale/ID switches)."""
        for tid in [k for k in self._states if k not in seen]:
            del self._states[tid]

    # =====================================================================
    # PER-TRACK ASSESSMENT
    # =====================================================================

    def _assess_one(self, track, pred, lane, lane_conf, lane_trusted, state, now):
        x1, y1, x2, y2 = track["xyxy"]
        cx, by = (x1 + x2) / 2.0, float(y2)
        current_lane = track.get("lane", UNKNOWN)

        state.heights.append((now, float(y2 - y1)))
        state.last_t = now

        # A box whose bottom edge is behind our bonnet has no observable
        # ground contact, so both its position AND every position
        # extrapolated from it are fiction. Without this check, large
        # partially-visible vehicles at the frame edge score HIGH on a
        # predicted "entry" into the ego lane that was never measured.
        observable = lane.is_contact_observable(y2)

        offset = lane.lateral_offset(cx, by) if lane_trusted else None
        if offset is not None:
            state.offsets.append((now, offset))

        # ---- factor 1: current lane conflict -------------------------
        factors = {}
        weights = {}
        lane_factor = self.LANE_BASELINE.get(current_lane, self.LANE_BASELINE[UNKNOWN])
        factors["lane"] = lane_factor
        weights["lane"] = self.W_LANE_CONFLICT

        # ---- factors 2/3/5: require motion + lane geometry -----------
        predicted_lane = current_lane
        ttc = None
        traj_factor = None
        conv_factor = None

        if pred is not None and lane_trusted and observable and lane.ego_left_coeffs is not None:
            traj_factor, ttc, predicted_lane = self._trajectory_conflict(pred, lane)
            conv_factor = self._convergence(pred, lane, state, now)

        if traj_factor is not None:
            factors["trajectory"] = traj_factor
            weights["trajectory"] = self.W_TRAJECTORY
            factors["ttc"] = self._ttc_urgency(ttc)
            weights["ttc"] = self.W_TIME_TO_CONFLICT
        if conv_factor is not None:
            factors["convergence"] = conv_factor
            weights["convergence"] = self.W_CONVERGENCE

        # ---- factor 4: image-space proximity (never distance) --------
        factors["proximity"] = self._proximity(y1, y2, state)
        weights["proximity"] = self.W_PROXIMITY

        # ---- factor 6: prediction confidence -------------------------
        pred_conf = float(pred.confidence) if pred is not None else 0.0
        factors["pred_conf"] = pred_conf
        weights["pred_conf"] = self.W_PRED_CONFIDENCE

        # ---- factor 7: persistence -----------------------------------
        factors["persistence"] = min(1.0, state.high_frames / 5.0)
        weights["persistence"] = self.W_PERSISTENCE

        # ---- weighted sum over AVAILABLE factors only ----------------
        total_w = sum(weights.values())
        raw = sum(factors[k] * weights[k] for k in factors) / total_w if total_w else 0.0
        raw = float(np.clip(raw, 0.0, 1.0))

        # When lane geometry is untrustworthy the lane-derived factors are
        # absent, so the score rests mostly on apparent size. Size alone must
        # not raise a HIGH warning -- cap unless proximity is overwhelming.
        if not lane_trusted and factors["proximity"] < self.OVERWHELMING_PROXIMITY:
            raw = min(raw, self.LANE_LOST_SCORE_CAP)

        # No motion estimate yet (new/short/reacquired track): we cannot tell
        # an approaching vehicle from a receding one, so withhold HIGH.
        if "trajectory" not in factors:
            raw = min(raw, self.NO_PREDICTION_SCORE_CAP)

        # ---- temporal smoothing + hysteresis -------------------------
        state.score_ema = raw if state.score_ema is None else (
            self.SCORE_ALPHA * raw + (1 - self.SCORE_ALPHA) * state.score_ema
        )
        score = float(np.clip(state.score_ema, 0.0, 1.0))
        level = self._level_with_hysteresis(state, score)

        risk_conf = self._risk_confidence(pred_conf, lane_conf, current_lane, track, state)
        lane_conflict = (current_lane == EGO) or (predicted_lane == EGO)

        return RiskAssessment(
            track_id=int(track["id"]),
            risk_score=score,
            risk_level=level,
            time_to_conflict=ttc,
            current_lane=current_lane,
            predicted_lane=predicted_lane,
            lane_conflict=lane_conflict,
            prediction_confidence=pred_conf,
            risk_confidence=risk_conf,
            reason=self._reason(current_lane, predicted_lane, ttc, factors,
                                lane_trusted, observable),
            raw_score=raw,
            factors=factors,
        )

    # =====================================================================
    # FACTORS
    # =====================================================================

    def _trajectory_conflict(self, pred, lane):
        """
        Fraction of predicted horizons landing inside the ego lane, weighted
        so that nearer horizons matter more, plus the earliest conflict time.
        """
        weighted_hits = 0.0
        weight_sum = 0.0
        first_conflict = None
        predicted_lane = None

        for horizon, px, py in pred.points:
            # Nearer horizons carry more weight: a 3 s constant-velocity
            # extrapolation is far weaker evidence than a 0.5 s one.
            w = 1.0 / horizon
            label = lane.classify_point(px, py)
            if horizon <= 1.0 or predicted_lane is None:
                predicted_lane = label          # report the near-term outcome
            if label == EGO:
                weighted_hits += w
                if first_conflict is None:
                    first_conflict = horizon
            weight_sum += w

        factor = weighted_hits / weight_sum if weight_sum else 0.0
        return float(np.clip(factor, 0.0, 1.0)), first_conflict, predicted_lane or UNKNOWN

    def _convergence(self, pred, lane, state, now):
        """
        Is the object moving toward the ego-lane centre?

        Uses |lateral_offset| now vs. at the 1 s prediction. Shrinking
        magnitude means converging on our lane; growing means departing.
        """
        offset_now = lane.lateral_offset(pred.x, pred.y)
        if offset_now is None:
            return None

        target = next((p for p in pred.points if abs(p[0] - 1.0) < 1e-6), None)
        if target is None:
            return None
        offset_future = lane.lateral_offset(target[1], target[2])
        if offset_future is None:
            return None

        delta = abs(offset_now) - abs(offset_future)   # >0 means approaching
        if delta <= 0:
            return 0.0                                  # moving away -> no risk
        # Half an ego-lane-width of approach per second saturates the factor.
        return float(np.clip(delta / 0.5, 0.0, 1.0))

    def _proximity(self, y1, y2, state):
        """
        APPROXIMATE VISUAL PROXIMITY -- explicitly not physical distance.

        Combines how low in the frame the contact point sits, how tall the
        box is, and how fast it is growing. All three are apparent-size
        proxies that scale with both true distance and true object size,
        which is exactly why this factor carries a small weight.
        """
        box_h = float(y2 - y1)
        low_in_frame = np.clip(float(y2) / self.height, 0.0, 1.0)
        size = np.clip(box_h / (self.height * self.REF_BOX_HEIGHT_FRAC), 0.0, 1.0)

        growth = 0.0
        if len(state.heights) >= 3:
            t0, h0 = state.heights[0]
            t1, h1 = state.heights[-1]
            dt = t1 - t0
            if dt > 1e-6:
                rate = ((h1 - h0) / self.height) / dt
                growth = np.clip(rate / self.REF_GROWTH_PER_SEC, 0.0, 1.0)

        return float(np.clip(0.35 * low_in_frame + 0.35 * size + 0.30 * growth, 0.0, 1.0))

    def _ttc_urgency(self, ttc):
        if ttc is None:
            return 0.0
        for limit, urgency in self.TTC_URGENCY:
            if ttc <= limit:
                return urgency
        return 0.15

    def _risk_confidence(self, pred_conf, lane_conf, current_lane, track, state):
        """
        How much this assessment should be trusted -- reported separately
        from the score so a high score built on weak evidence is visible
        rather than hidden.
        """
        det_conf = float(track.get("conf", 0.0))
        history = min(1.0, len(state.heights) / 6.0)
        lane_term = np.clip(lane_conf / 0.7, 0.0, 1.0)
        if current_lane == UNKNOWN:
            lane_term *= 0.5        # unplaceable object -> degraded confidence

        conf = 0.30 * pred_conf + 0.25 * lane_term + 0.25 * det_conf + 0.20 * history
        return float(np.clip(conf, 0.0, 1.0))

    # =====================================================================
    # LEVELS
    # =====================================================================

    def _level_with_hysteresis(self, state, score):
        """
        HIGH requires the score to hold above threshold for several
        consecutive frames, and a margin below it to drop again. Without
        this the warning flickers on single-frame detector noise.
        """
        if score >= self.HIGH_THRESHOLD:
            state.high_frames += 1
        else:
            state.high_frames = 0

        current = state.level
        if current == "HIGH":
            if score < self.HIGH_THRESHOLD - self.HYSTERESIS:
                current = "MEDIUM" if score >= self.MEDIUM_THRESHOLD else "LOW"
        else:
            if state.high_frames >= self.HIGH_PERSISTENCE_FRAMES:
                current = "HIGH"
            elif score >= self.MEDIUM_THRESHOLD:
                current = "MEDIUM"
            elif current == "MEDIUM" and score >= self.MEDIUM_THRESHOLD - self.HYSTERESIS:
                current = "MEDIUM"
            else:
                current = "LOW"

        state.level = current
        return current

    # =====================================================================
    # EXPLANATION
    # =====================================================================

    def _reason(self, current_lane, predicted_lane, ttc, factors, lane_trusted,
                observable=True):
        if not observable:
            return "ground contact hidden by bonnet; position not measurable"
        if not lane_trusted:
            return "lane geometry unreliable; risk from apparent proximity only"
        if current_lane == EGO and predicted_lane == EGO:
            return "predicted trajectory remains inside ego lane"
        if current_lane != EGO and predicted_lane == EGO:
            return f"lateral trajectory approaches ego lane ({current_lane.split()[0].lower()} side)"
        if current_lane == EGO and predicted_lane != EGO:
            return "currently in ego lane but predicted to leave it"
        if current_lane == UNKNOWN:
            return "object could not be assigned to a lane; treated as uncertain"
        if factors.get("convergence", 0.0) > 0.3:
            return "moving toward ego lane but not predicted to enter yet"
        if factors.get("proximity", 0.0) > 0.6:
            return "outside ego lane but visually close"
        return "outside ego lane on a stable trajectory"

    # =====================================================================
    # VISUALIZATION
    # =====================================================================

    LEVEL_COLORS = {
        "HIGH": (0, 0, 255),
        "MEDIUM": (0, 165, 255),
        "LOW": (0, 200, 0),
    }

    def draw_vehicle_risk(self, frame, track, assessment):
        """Box + two compact label lines. HIGH is made visually obvious."""
        x1, y1, x2, y2 = track["xyxy"]
        level = assessment.risk_level
        color = self.LEVEL_COLORS[level]
        thickness = 4 if level == "HIGH" else 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        if level == "HIGH":
            # Corner ticks make a HIGH box readable even against busy night
            # traffic where a coloured outline alone is easy to miss.
            for cx, cy, dx, dy in (
                (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
            ):
                cv2.line(frame, (cx, cy), (cx + dx * 22, cy), color, 6)
                cv2.line(frame, (cx, cy), (cx, cy + dy * 22), color, 6)

        line1 = f"ID {track['id']} | {track['label']} {track['conf']:.2f}"
        line2 = f"{assessment.transition} | {level} {assessment.risk_score:.2f}"
        if assessment.time_to_conflict is not None:
            line2 += f" | {assessment.time_to_conflict:.1f}s"

        y_text = max(y1 - 30, 34)
        for i, text in enumerate((line1, line2)):
            cv2.putText(frame, text, (x1, y_text + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2 if i else 1)

    def draw_alert_banner(self, frame, assessments):
        """Single top-right banner for the highest-risk object, if any."""
        highs = [a for a in assessments if a.risk_level == "HIGH"]
        if not highs:
            return
        top = max(highs, key=lambda a: a.risk_score)
        text = f"! COLLISION RISK  ID {top.track_id}  {top.risk_score:.2f}"
        if top.time_to_conflict is not None:
            text += f"  conflict {top.time_to_conflict:.1f}s"

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        x, y = self.width - tw - 30, 40
        cv2.rectangle(frame, (x - 12, y - th - 12), (x + tw + 12, y + 14), (0, 0, 180), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
