"""
Constant-velocity trajectory prediction over ByteTrack identities.

This module answers exactly one question:

    "Where is this tracked object likely to be, t seconds from now?"

It deliberately does NOT answer "will it collide?" -- that belongs in
risk.py. Lane association likewise belongs to perception (lane.py); the
predictor only carries the lane label through as context.

Pipeline position:

    Detector.track()  ->  ByteTrack ids + boxes
    LaneDetector      ->  lane label per box
    Predictor.update()->  per-id position history        <- this module
    Predictor.predict()-> constant-velocity extrapolation

UNITS -- important:
    All velocities are in IMAGE PIXELS PER SECOND, not metres per second.
    There is no depth estimate or camera calibration in this project yet,
    so pixel motion cannot be converted to real-world speed: a distant
    vehicle moving fast produces less pixel motion than a near vehicle
    moving slowly. Every field below is therefore named in pixel terms and
    must not be interpreted as physical speed.

TIME:
    Timestamps are VIDEO time (frame_index / video_fps), not wall-clock
    time. Prediction must describe the world in the video, so it has to be
    independent of how fast this laptop happens to process frames.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Prediction:
    """A single track's motion estimate and extrapolated future path."""
    track_id: int
    x: float
    y: float
    vx: float                       # px/s in image space
    vy: float                       # px/s in image space
    speed: float                    # px/s, magnitude
    heading: float                  # degrees, 0 = +x (right), 90 = +y (down)
    confidence: float
    lane: str
    n_obs: int
    age: float                      # seconds since last observation
    points: List[Tuple[float, float, float]] = field(default_factory=list)
    # points: (horizon_seconds, predicted_x, predicted_y)


class _TrackState:
    __slots__ = ("history", "vx", "vy", "jitter", "fit_error", "last_t", "lane")

    def __init__(self, maxlen: int):
        self.history: deque = deque(maxlen=maxlen)
        self.vx: Optional[float] = None
        self.vy: Optional[float] = None
        self.jitter: float = 0.0
        self.fit_error: float = 0.0
        self.last_t: float = -1e9
        self.lane: str = "UNKNOWN"

    def reset(self):
        self.history.clear()
        self.vx = self.vy = None
        self.jitter = 0.0
        self.fit_error = 0.0


class Predictor:
    """Per-track constant-velocity predictor driven by ByteTrack ids."""

    # -- history ---------------------------------------------------------
    MAX_HISTORY = 12          # ~0.5 s at 25 fps; bounds memory per track
    MIN_OBS = 5               # below this, no prediction is emitted at all
    GOOD_OBS = 10             # at/above this, the history term is saturated

    # -- lifetime ---------------------------------------------------------
    STALE_TIMEOUT = 1.0       # s of video time before a track is forgotten
    REACQUIRE_GAP = 0.4       # s gap that invalidates the old history

    # -- velocity smoothing -----------------------------------------------
    VEL_ALPHA = 0.4           # EMA weight on each new regression estimate

    # -- confidence scaling ------------------------------------------------
    FIT_TOLERANCE_PX = 12.0   # regression RMS error that halves the fit term
    JITTER_TOLERANCE = 220.0  # px/s of velocity churn that kills stability

    # -- output ------------------------------------------------------------
    HORIZONS = (0.5, 1.0, 1.5, 2.0, 3.0)
    MIN_DRAW_CONF = 0.40      # below this, nothing is drawn
    # All horizons stay available through predict()/predict_all(); the
    # display is capped because a 3 s extrapolation of a fast pixel velocity
    # draws a line across the whole frame, which both clutters the view and
    # overstates how far ahead a constant-velocity model is credible.
    DRAW_HORIZON = 1.5

    def __init__(
        self,
        max_history: int = MAX_HISTORY,
        min_obs: int = MIN_OBS,
        stale_timeout: float = STALE_TIMEOUT,
        horizons: Tuple[float, ...] = HORIZONS,
        vel_alpha: float = VEL_ALPHA,
    ):
        self.max_history = max_history
        self.min_obs = min_obs
        self.stale_timeout = stale_timeout
        self.horizons = tuple(horizons)
        self.vel_alpha = vel_alpha
        self._tracks: Dict[int, _TrackState] = {}

    # =====================================================================
    # INGEST
    # =====================================================================

    def update(self, track_id, x, y, timestamp, lane="UNKNOWN"):
        """
        Record one ground-contact observation for a track.

        `x`, `y` must be the BOTTOM-CENTRE of the bounding box, not its
        centre: the bottom edge is where the vehicle meets the road, so it
        moves with the vehicle. The box centre also moves when the box
        merely grows as the vehicle approaches, which would be read as
        motion that is not happening.
        """
        if track_id is None or int(track_id) < 0:
            return                                    # untracked detection
        track_id = int(track_id)

        state = self._tracks.get(track_id)
        if state is None:
            state = _TrackState(self.max_history)
            self._tracks[track_id] = state
        elif timestamp - state.last_t > self.REACQUIRE_GAP:
            # Same id reappearing after an occlusion. The object may have
            # moved a long way in between, so stitching the new position
            # onto the old history would fabricate a huge velocity.
            state.reset()

        state.history.append((float(timestamp), float(x), float(y)))
        state.last_t = float(timestamp)
        state.lane = lane
        self._estimate_velocity(state)

    def _estimate_velocity(self, state):
        n = len(state.history)
        if n < self.min_obs:
            return

        arr = np.asarray(state.history, dtype=np.float64)
        t = arr[:, 0] - arr[0, 0]
        xs, ys = arr[:, 1], arr[:, 2]
        if t[-1] - t[0] <= 1e-6:
            return

        # Least-squares line through ALL recent observations; the slope is
        # the velocity directly. A two-frame difference would divide a few
        # pixels of detector jitter by ~0.04 s and report hundreds of px/s
        # of noise. Regression over ~0.5 s averages that jitter out while
        # still tracking genuine acceleration quickly enough.
        vx_raw, x0 = np.polyfit(t, xs, 1)
        vy_raw, y0 = np.polyfit(t, ys, 1)

        state.fit_error = float(np.sqrt(np.mean(
            (np.polyval([vx_raw, x0], t) - xs) ** 2
            + (np.polyval([vy_raw, y0], t) - ys) ** 2
        )))

        if state.vx is None:
            state.vx, state.vy = float(vx_raw), float(vy_raw)
            return

        # How much this estimate disagrees with the running one. Sustained
        # disagreement means the constant-velocity assumption is a poor fit
        # for this object, which must lower confidence.
        delta = float(np.hypot(vx_raw - state.vx, vy_raw - state.vy))
        state.jitter = 0.7 * state.jitter + 0.3 * delta

        a = self.vel_alpha
        state.vx = a * float(vx_raw) + (1 - a) * state.vx
        state.vy = a * float(vy_raw) + (1 - a) * state.vy

    def prune(self, now):
        """Drop tracks not seen for `stale_timeout` seconds of video time."""
        stale = [tid for tid, s in self._tracks.items()
                 if now - s.last_t > self.stale_timeout]
        for tid in stale:
            del self._tracks[tid]
        return len(stale)

    # =====================================================================
    # PREDICT
    # =====================================================================

    def predict(self, track_id, horizon, now=None) -> Optional[Tuple[float, float]]:
        """Predicted (x, y) for one track at `horizon` seconds ahead."""
        state = self._tracks.get(int(track_id))
        if state is None or len(state.history) < self.min_obs or state.vx is None:
            return None
        _, x, y = state.history[-1]
        return (x + state.vx * horizon, y + state.vy * horizon)

    def predict_all(self, now) -> List[Prediction]:
        """Motion estimates for every track with sufficient history."""
        out = []
        for tid, st in self._tracks.items():
            n = len(st.history)
            if n < self.min_obs or st.vx is None:
                continue                       # brand-new track: no output

            _, x, y = st.history[-1]
            age = now - st.last_t
            conf = self._confidence(st, n, age)

            points = [(h, x + st.vx * h, y + st.vy * h) for h in self.horizons]
            out.append(Prediction(
                track_id=tid, x=x, y=y, vx=st.vx, vy=st.vy,
                speed=float(np.hypot(st.vx, st.vy)),
                heading=float(np.degrees(np.arctan2(st.vy, st.vx))),
                confidence=conf, lane=st.lane, n_obs=n, age=age, points=points,
            ))
        return out

    def _confidence(self, state, n_obs, age):
        """
        Confidence that this constant-velocity extrapolation is meaningful.

        Four independent ways the estimate can be untrustworthy, each of
        which must be able to pull the score down on its own.
        """
        # 1. How much history backs the fit.
        obs = np.clip((n_obs - self.min_obs) / max(1, self.GOOD_OBS - self.min_obs), 0, 1)
        # 2. How well a straight line actually described that history.
        fit = np.clip(1.0 - state.fit_error / self.FIT_TOLERANCE_PX, 0, 1)
        # 3. How steady the velocity estimate has been between frames.
        stable = np.clip(1.0 - state.jitter / self.JITTER_TOLERANCE, 0, 1)
        # 4. How recently the track was actually observed (extrapolating
        #    from a stale observation is guesswork).
        fresh = np.clip(1.0 - age / self.stale_timeout, 0, 1)

        conf = 0.35 * obs + 0.30 * fit + 0.20 * stable + 0.15 * fresh
        return float(np.clip(conf, 0.0, 1.0))

    # =====================================================================
    # VISUALIZATION
    # =====================================================================

    def draw_predictions(self, frame, predictions, lane_colors=None):
        """Draw predicted paths for sufficiently confident tracks only."""
        drawn = 0
        for p in predictions:
            if p.confidence < self.MIN_DRAW_CONF:
                continue
            if p.speed < 8.0:
                continue        # essentially stationary; a path would be noise

            color = (lane_colors or {}).get(p.lane, (0, 255, 255))
            pts = [(int(p.x), int(p.y))] + [
                (int(px), int(py)) for h, px, py in p.points if h <= self.DRAW_HORIZON
            ]
            if len(pts) < 2:
                continue

            # Dotted trail: opacity of intent decreases with horizon, so the
            # far end is drawn thinner rather than as a solid claim.
            for i in range(len(pts) - 1):
                thickness = 3 if i < 2 else 2
                cv2.line(frame, pts[i], pts[i + 1], color, thickness)
            for i, pt in enumerate(pts[1:], start=1):
                cv2.circle(frame, pt, max(2, 5 - i), color, -1)

            cv2.circle(frame, pts[0], 5, (0, 0, 255), -1)
            cv2.arrowedLine(frame, pts[-2], pts[-1], color, 2, tipLength=0.4)
            drawn += 1
        return drawn

    def draw_track_info(self, frame, prediction, anchor_xy, color):
        """Compact second label line under the existing detection label."""
        x, y = anchor_xy
        cv2.putText(
            frame,
            f"v({prediction.vx:+.0f},{prediction.vy:+.0f})px/s "
            f"PRED {prediction.confidence:.2f}",
            (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
        )

    # =====================================================================
    # INTROSPECTION (used by tests / reporting)
    # =====================================================================

    @property
    def active_tracks(self) -> int:
        return len(self._tracks)

    def history_length(self, track_id) -> int:
        st = self._tracks.get(int(track_id))
        return len(st.history) if st else 0
