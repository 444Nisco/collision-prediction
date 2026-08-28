"""
Lane perception for the collision-prediction pipeline.

Per frame:

    frame (+ YOLO vehicle boxes)
      -> CLAHE + horizontal top-hat        (bright narrow stripes only)
      -> vehicle-box + road-ROI masking    (drop plates, lights, badges)
      -> connected-component shape filter  (image space, before warping)
      -> perspective warp of the MASK      (bird's-eye; lanes ~vertical)
      -> sliding-window search per side    (anchored on prior/previous fit)
      -> polynomial fit + coverage score   (per-boundary confidence)
      -> gated temporal smoothing          (reject/decay bad detections)

Three concerns the previous implementation conflated are kept separate:

  * LANE PERCEPTION    -> detect()
  * EGO LANE ESTIMATE  -> estimate_ego_lane()
  * OBJECT ASSOCIATION -> associate_vehicle()

Two ordering decisions matter and are easy to get wrong:

1. Lane-pixel extraction and shape filtering happen in ORIGINAL image space,
   and only the finished binary mask is warped. The warp stretches the road
   band roughly 4x vertically, so any edge -- a car's door line, a barrier --
   becomes long and thin. Filtering for "thin and elongated" after the warp
   therefore accepts everything; filtering before it is meaningful.

2. Confidence is driven by how much of the boundary's length is actually
   supported by evidence (row coverage) and by how vertical the fit is in
   bird's-eye space -- NOT by raw pixel count. Pixel count is maximised by
   clutter, which is exactly what must not be trusted.
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class BoundaryState:
    coeffs: Optional[np.ndarray] = None
    confidence: float = 0.0
    misses: int = 0


class LaneDetector:

    # -- geometry (calibrated for this camera; see CALIBRATION note) -----
    Y_BOTTOM_FRAC = 0.5972
    Y_TOP_FRAC = 0.4120
    SRC_FRACS = [
        (-0.1292, Y_BOTTOM_FRAC),
        (0.1610, Y_TOP_FRAC),
        (0.7358, Y_TOP_FRAC),
        (0.9813, Y_BOTTOM_FRAC),
    ]
    # Where the ego-lane boundaries sit in warp space under this calibration.
    PRIOR_LEFT_X = 175.0
    PRIOR_RIGHT_X = 525.0

    # -- lane-pixel extraction -------------------------------------------
    TOPHAT_KERNEL = (41, 3)
    TOPHAT_THRESH = 18
    MIN_BLOB_AREA = 12
    MAX_BLOB_AREA = 3000
    MAX_BLOB_WIDTH = 90
    MIN_ELONGATION = 1.6
    BOX_PAD = 8

    # -- search / fitting -------------------------------------------------
    N_WINDOWS = 10
    WINDOW_MARGIN = 55
    MIN_WINDOW_PIX = 12
    MIN_WINDOWS_LINEAR = 2
    MIN_WINDOWS_QUADRATIC = 5
    # Confidence for a boundary whose position was seen but whose shape was
    # borrowed. Deliberately just above MIN_ACCEPT_CONF: usable, never strong.
    POSITION_ONLY_CONF = 0.40

    # -- temporal gating ---------------------------------------------------
    MIN_ACCEPT_CONF = 0.35
    MAX_JUMP_PX = 70
    MAX_MISSES = 20
    CONF_DECAY = 0.90
    REACQUIRE_MISSES = 6

    # -- downstream gating -------------------------------------------------
    MIN_ASSOC_CONF = 0.35
    MIN_LANE_WIDTH = 180.0
    MAX_LANE_WIDTH = 620.0

    def __init__(
        self,
        width,
        height,
        detect_every_n_frames=1,
        warp_width=700,
        warp_height=500,
    ):
        self.width = width
        self.height = height
        self.warp_w = warp_width
        self.warp_h = warp_height
        self.detect_every_n = max(1, detect_every_n_frames)
        self.frame_count = 0

        src = np.float32([[fx * width, fy * height] for fx, fy in self.SRC_FRACS])
        dst = np.float32([
            [0, self.warp_h], [0, 0], [self.warp_w, 0], [self.warp_w, self.warp_h],
        ])
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)

        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self.TOPHAT_KERNEL)
        self.road_roi = self._build_road_roi()

        self.left = BoundaryState()
        self.right = BoundaryState()

        self.ego_left_coeffs = None
        self.ego_right_coeffs = None
        self.lane_confidence = 0.0
        self.lane_width_estimate = self.PRIOR_RIGHT_X - self.PRIOR_LEFT_X

    def _build_road_roi(self):
        # Slightly wider/taller than the warp trapezoid so the warp does not
        # sample a hard mask edge. Bottom stops above the hood: this dashcam's
        # bonnet fills the lower ~40% of the frame and is pure noise.
        m = np.zeros((self.height, self.width), np.uint8)
        poly = np.array([
            [0, int(self.height * 0.615)],
            [int(self.width * 0.14), int(self.height * 0.400)],
            [int(self.width * 0.76), int(self.height * 0.400)],
            [self.width, int(self.height * 0.615)],
        ], np.int32)
        cv2.fillPoly(m, [poly], 255)
        return m

    # =====================================================================
    # LANE PERCEPTION
    # =====================================================================

    def detect(self, frame, vehicle_boxes=None):
        """Update lane state. `vehicle_boxes` is an iterable of (x1,y1,x2,y2)."""
        self.frame_count += 1

        should_run = (
            self.frame_count == 1
            or self.frame_count % self.detect_every_n == 0
            or (self.left.coeffs is None and self.right.coeffs is None)
        )

        if should_run:
            mask = self._lane_pixel_mask(frame, vehicle_boxes)
            warped = cv2.warpPerspective(
                mask, self.M, (self.warp_w, self.warp_h), flags=cv2.INTER_NEAREST,
            )
            self._update_boundary(self.left, *self._detect_side(warped, "left"))
            self._update_boundary(self.right, *self._detect_side(warped, "right"))

        self.estimate_ego_lane()
        return self.lane_confidence

    def _lane_pixel_mask(self, frame, vehicle_boxes):
        gray = self.clahe.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Top-hat with a wide, short kernel keeps only structures that are
        # narrower than the kernel horizontally AND brighter than their
        # horizontal surroundings. Lane stripes qualify. Car bodies, barrier
        # faces and headlight halos are far wider, so they are suppressed --
        # this is what a global brightness threshold could never do at night.
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, self.tophat_kernel)
        _, binary = cv2.threshold(tophat, self.TOPHAT_THRESH, 255, cv2.THRESH_BINARY)

        roi = self.road_roi.copy()
        if vehicle_boxes is not None:
            for x1, y1, x2, y2 in vehicle_boxes:
                cv2.rectangle(
                    roi,
                    (int(x1) - self.BOX_PAD, int(y1) - self.BOX_PAD),
                    (int(x2) + self.BOX_PAD, int(y2) + self.BOX_PAD),
                    0, -1,
                )
        binary = cv2.bitwise_and(binary, roi)

        return self._shape_filter(binary)

    def _shape_filter(self, binary):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        out = np.zeros_like(binary)
        for i in range(1, n):
            _, _, w, h, area = stats[i]
            if area < self.MIN_BLOB_AREA or area > self.MAX_BLOB_AREA:
                continue
            if w > self.MAX_BLOB_WIDTH:
                continue
            if max(w, h) / max(1.0, float(min(w, h))) < self.MIN_ELONGATION:
                continue
            out[labels == i] = 255
        return out

    def _detect_side(self, warped, side):
        state = self.left if side == "left" else self.right
        other = self.right if side == "left" else self.left

        if state.coeffs is not None and state.misses < self.REACQUIRE_MISSES:
            anchor = float(np.polyval(state.coeffs, self.warp_h - 1))
        else:
            anchor = self.PRIOR_LEFT_X if side == "left" else self.PRIOR_RIGHT_X

        coeffs, conf, observation = self._sliding_window_fit(warped, anchor)
        if coeffs is not None:
            return coeffs, conf

        # Dashed markings under heavy occlusion frequently leave exactly one
        # visible dash. That fixes the boundary's POSITION but says nothing
        # about its direction, so fitting a curve to it would invent one.
        # Instead borrow the shape we already believe (this boundary's own
        # history, else the opposite boundary, which is near-parallel) and
        # slide it sideways onto the observed dash.
        if observation is None:
            return None, 0.0
        shape = state.coeffs if state.coeffs is not None else other.coeffs
        if shape is None:
            return None, 0.0

        obs_x, obs_y = observation
        shifted = np.array(shape, dtype=np.float64).copy()
        shifted[-1] += obs_x - float(np.polyval(shape, obs_y))
        return shifted, self.POSITION_ONLY_CONF

    def _sliding_window_fit(self, warped, anchor_x):
        h, w = warped.shape
        win_h = h // self.N_WINDOWS
        x_current = anchor_x

        xs_all, ys_all = [], []
        centers_x, centers_y = [], []

        for i in range(self.N_WINDOWS):
            y_low = h - (i + 1) * win_h
            y_high = h - i * win_h
            x_low = int(max(x_current - self.WINDOW_MARGIN, 0))
            x_high = int(min(x_current + self.WINDOW_MARGIN, w))
            if x_high <= x_low:
                break

            ys, xs = np.nonzero(warped[y_low:y_high, x_low:x_high])
            if len(xs) >= self.MIN_WINDOW_PIX:
                x_current = float(np.mean(xs) + x_low)
                centers_x.append(x_current)
                centers_y.append((y_low + y_high) / 2.0)
                xs_all.extend((xs + x_low).tolist())
                ys_all.extend((ys + y_low).tolist())

        hits = len(centers_x)
        if hits == 0:
            return None, 0.0, None
        if hits < self.MIN_WINDOWS_LINEAR:
            # Position is observable, direction is not. Report it as a bare
            # observation so the caller can attach a borrowed shape to it.
            return None, 0.0, (centers_x[0], centers_y[0])

        xs_all = np.asarray(xs_all, dtype=np.float64)
        ys_all = np.asarray(ys_all, dtype=np.float64)

        # A quadratic needs enough vertical spread to be meaningful; fitting
        # one to a couple of nearby windows extrapolates wildly outside the
        # supported range. Fall back to a line, which degrades gracefully.
        if hits >= self.MIN_WINDOWS_QUADRATIC:
            coeffs = np.polyfit(ys_all, xs_all, 2)
        else:
            lin = np.polyfit(ys_all, xs_all, 1)
            coeffs = np.array([0.0, lin[0], lin[1]])

        return coeffs, self._score(coeffs, hits, centers_y), None

    def _score(self, coeffs, hits, centers_y):
        coverage = hits / float(self.N_WINDOWS)

        # Span of the boundary that is actually backed by evidence.
        span = (max(centers_y) - min(centers_y)) / float(self.warp_h - 1) if hits > 1 else 0.0

        # Real lane boundaries are near-vertical in bird's-eye view. A fit
        # that wanders far horizontally is almost always clutter.
        dx = abs(np.polyval(coeffs, 0) - np.polyval(coeffs, self.warp_h - 1))
        verticality = float(np.clip(1.0 - dx / 260.0, 0.0, 1.0))

        conf = 0.40 * coverage + 0.25 * span + 0.35 * verticality
        return float(np.clip(conf, 0.0, 1.0))

    def _update_boundary(self, state, new_coeffs, new_conf):
        ref_y = self.warp_h - 1

        if new_coeffs is None or new_conf < self.MIN_ACCEPT_CONF:
            state.misses += 1
            state.confidence *= self.CONF_DECAY
            if state.misses > self.MAX_MISSES:
                state.coeffs = None
                state.confidence = 0.0
            return

        continuous = state.coeffs is not None and state.misses < self.REACQUIRE_MISSES

        if continuous:
            jump = abs(np.polyval(new_coeffs, ref_y) - np.polyval(state.coeffs, ref_y))
            if jump > self.MAX_JUMP_PX:
                # Plausible-looking but inconsistent with recent history:
                # more likely a false lock onto a barrier or vehicle edge
                # than a real instantaneous lane jump. Count it as a miss.
                state.misses += 1
                state.confidence *= self.CONF_DECAY
                return
            alpha = float(np.clip(new_conf, 0.15, 0.5))
            state.coeffs = alpha * new_coeffs + (1.0 - alpha) * state.coeffs
        else:
            state.coeffs = new_coeffs

        state.confidence = float(np.clip(0.5 * state.confidence + 0.5 * new_conf, 0.0, 1.0))
        state.misses = 0

    # =====================================================================
    # EGO LANE ESTIMATION
    # =====================================================================

    def estimate_ego_lane(self):
        """
        Derive the ego lane from perceived boundaries.

        The warp's reference column is a fixed *camera-mounting* constant,
        not an assumption that the ego lane is centred in the image: it is
        where the rigidly-mounted camera sits, which does not move when the
        car drifts. What moves is which detected boundaries straddle it --
        which is what lets this track drift, lane changes and curves.
        """
        ref_y = self.warp_h - 1
        left, right = self.left, self.right

        both = left.coeffs is not None and right.coeffs is not None
        if both:
            width = np.polyval(right.coeffs, ref_y) - np.polyval(left.coeffs, ref_y)
            if self.MIN_LANE_WIDTH < width < self.MAX_LANE_WIDTH:
                self.lane_width_estimate = 0.9 * self.lane_width_estimate + 0.1 * width
                self.ego_left_coeffs = left.coeffs
                self.ego_right_coeffs = right.coeffs
                self.lane_confidence = min(left.confidence, right.confidence)
                return
            # Both boundaries found but the implied lane width is impossible,
            # so at least one is wrong. Prefer the more confident one rather
            # than reporting a confident but geometrically absurd lane.
            stronger = left if left.confidence >= right.confidence else right
            self._single_boundary(stronger, stronger is left, penalty=0.45)
            return

        if left.coeffs is not None:
            self._single_boundary(left, True, penalty=0.60)
        elif right.coeffs is not None:
            self._single_boundary(right, False, penalty=0.60)
        else:
            # Nothing usable: hold previous geometry but let confidence decay
            # rather than keeping a stale high value.
            self.lane_confidence *= self.CONF_DECAY
            if self.lane_confidence < 0.05:
                self.ego_left_coeffs = None
                self.ego_right_coeffs = None
                self.lane_confidence = 0.0

    def _single_boundary(self, state, is_left, penalty):
        inferred = state.coeffs.copy()
        if is_left:
            inferred[-1] += self.lane_width_estimate
            self.ego_left_coeffs = state.coeffs
            self.ego_right_coeffs = inferred
        else:
            inferred[-1] -= self.lane_width_estimate
            self.ego_left_coeffs = inferred
            self.ego_right_coeffs = state.coeffs
        self.lane_confidence = state.confidence * penalty

    # =====================================================================
    # OBJECT ASSOCIATION
    # =====================================================================

    def lateral_offset(self, x, y):
        """
        Signed lateral position of an image-space ground point:

            0.0 = ego-lane centre
           -1.0 = on the left ego boundary
           +1.0 = on the right ego boundary
           |v| > 1 = outside the ego lane

        Returns None when no ego geometry exists. Deliberately NOT gated on
        lane confidence: callers (e.g. RiskAnalyzer) need the raw geometric
        answer plus the confidence separately, so they can decide how much
        to trust it rather than being handed "UNKNOWN".
        """
        if self.ego_left_coeffs is None or self.ego_right_coeffs is None:
            return None

        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        wx, wy = cv2.perspectiveTransform(pt, self.M)[0, 0]
        wy = float(np.clip(wy, 0, self.warp_h - 1))

        left_x = float(np.polyval(self.ego_left_coeffs, wy))
        right_x = float(np.polyval(self.ego_right_coeffs, wy))
        half_width = (right_x - left_x) / 2.0
        if half_width <= 1e-6:
            return None
        return (wx - (left_x + right_x) / 2.0) / half_width

    def classify_point(self, x, y):
        """Lane label for an arbitrary ground point (e.g. a predicted position)."""
        offset = self.lateral_offset(x, y)
        if offset is None:
            return "UNKNOWN"
        if offset < -1.0:
            return "LEFT LANE"
        if offset > 1.0:
            return "RIGHT LANE"
        return "EGO LANE"

    def is_contact_observable(self, y2):
        """
        True when a box's bottom edge is above the bonnet, i.e. the vehicle's
        ground contact is actually visible.

        The limit is asymmetric on purpose: above the road band the vehicle
        is merely farther away and the fitted curve still extrapolates
        meaningfully, but below it the contact point is occluded by our own
        bonnet and any position answer would be invented. Callers that
        extrapolate from this point (risk assessment) must check this too,
        not just callers that classify it.
        """
        return float(y2) <= self.height * (self.Y_BOTTOM_FRAC + 0.06)

    def associate_vehicle(self, x1, y1, x2, y2):
        """Classify a tracked box's ground-contact point into a lane."""
        if (
            self.lane_confidence < self.MIN_ASSOC_CONF
            or self.ego_left_coeffs is None
            or self.ego_right_coeffs is None
        ):
            return "UNKNOWN"

        if not self.is_contact_observable(y2):
            return "UNKNOWN"

        # Boundaries are curves, so they are evaluated at the vehicle's own
        # row (inside lateral_offset), not at a fixed row.
        return self.classify_point((x1 + x2) / 2.0, float(y2))

    # =====================================================================
    # VISUALIZATION
    # =====================================================================

    def draw(self, frame):
        self._draw_ego_fill(frame)
        self._draw_boundary(frame, self.ego_left_coeffs)
        self._draw_boundary(frame, self.ego_right_coeffs)
        self._draw_status(frame)
        return frame

    def _sample_points(self, coeffs, n=30):
        ys = np.linspace(0, self.warp_h - 1, n)
        xs = np.polyval(coeffs, ys)
        pts = np.stack([xs, ys], axis=1).astype(np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Minv).reshape(-1, 2)

    def _draw_boundary(self, frame, coeffs):
        if coeffs is None:
            return
        pts = self._sample_points(coeffs).astype(np.int32)
        if self.lane_confidence >= 0.5:
            cv2.polylines(frame, [pts], False, (0, 255, 0), 4)      # confident
        else:
            for i in range(0, len(pts) - 1, 2):                      # uncertain
                cv2.line(frame, tuple(pts[i]), tuple(pts[i + 1]), (0, 165, 255), 3)

    def _draw_ego_fill(self, frame):
        if (
            self.ego_left_coeffs is None
            or self.ego_right_coeffs is None
            or self.lane_confidence < 0.35
        ):
            return
        left_pts = self._sample_points(self.ego_left_coeffs)
        right_pts = self._sample_points(self.ego_right_coeffs)
        poly = np.vstack([left_pts, right_pts[::-1]]).astype(np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], (0, 200, 0))
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

    def _draw_status(self, frame):
        if self.lane_confidence >= 0.5:
            color, label = (0, 255, 0), "LANE OK"
        elif self.lane_confidence >= self.MIN_ASSOC_CONF:
            color, label = (0, 165, 255), "LANE WEAK"
        else:
            color, label = (0, 0, 255), "LANE LOST"
        cv2.putText(
            frame,
            f"{label} | CONF {self.lane_confidence:.2f} "
            f"| L {self.left.confidence:.2f} R {self.right.confidence:.2f}",
            (10, self.height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
        )
