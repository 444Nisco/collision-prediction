"""
Perception pipeline entry point.

    video -> YOLO11 + ByteTrack -> lane perception -> lane association -> display

Run from the project root:

    python -m src.video_input

YOLO runs BEFORE lane detection because the lane detector uses the vehicle
boxes to mask out cars: in this footage plates, tail lights and badges are
by far the strongest bright-stripe features, and without suppressing them
they dominate the lane-pixel mask.
"""

import argparse
import os
import time

import cv2

from src.detector import Detector
from src.lane import LaneDetector
from src.predictor import Predictor
from src.risk import RiskAnalyzer

VIDEO_PATH = "data/raw/night_heavy.mp4"

LANE_COLORS = {
    "EGO LANE": (0, 0, 255),
    "LEFT LANE": (255, 200, 0),
    "RIGHT LANE": (255, 0, 200),
    "UNKNOWN": (160, 160, 160),
}


def parse_args():
    p = argparse.ArgumentParser(description="Night-traffic perception pipeline")
    p.add_argument("--video", default=VIDEO_PATH)
    p.add_argument("--save", default=None, help="optional output .mp4 path")
    p.add_argument("--no-display", action="store_true", help="benchmark without a window")
    p.add_argument("--lane-every", type=int, default=1,
                   help="run lane detection every N frames (temporal tracking fills the gaps)")
    return p.parse_args()


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: could not open video: {args.video}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("=" * 42)
    print("AI PERCEPTION SYSTEM")
    print("=" * 42)
    print(f"Resolution : {width}x{height}")
    print(f"Video FPS  : {video_fps:.2f}")
    print(f"Frames     : {total_frames}")
    print("=" * 42)

    detector = Detector()
    lane_detector = LaneDetector(width, height, detect_every_n_frames=args.lane_every)
    predictor = Predictor()
    risk_analyzer = RiskAnalyzer(width, height, horizons=predictor.HORIZONS)

    writer = None
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        # 'avc1' is H.264, which QuickTime plays natively. OpenCV's 'mp4v'
        # writes MPEG-4 Part 2, which QuickTime on modern macOS often
        # refuses. Fall back to mp4v only if this build lacks an H.264
        # encoder, and say so rather than silently producing a file the
        # user cannot open.
        writer = cv2.VideoWriter(
            args.save, cv2.VideoWriter_fourcc(*"avc1"), video_fps or 25.0, (width, height)
        )
        if not writer.isOpened():
            print("WARNING: H.264 (avc1) unavailable; falling back to mp4v. "
                  "The result may not play in QuickTime.")
            writer = cv2.VideoWriter(
                args.save, cv2.VideoWriter_fourcc(*"mp4v"), video_fps or 25.0, (width, height)
            )
        if not writer.isOpened():
            print(f"ERROR: could not open video writer for {args.save}")
            return

    print("YOLO + ByteTrack initialized.")
    print("Lane detector initialized.")
    print("Press Q to quit.")

    frame_index = 0
    yolo_time = 0.0
    lane_time = 0.0
    predict_time = 0.0
    risk_time = 0.0
    loop_start = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video finished.")
            break
        frame_index += 1

        # ---- detection + tracking (unchanged behaviour) ----
        t0 = time.perf_counter()
        result = detector.track(frame)
        yolo_time += time.perf_counter() - t0

        tracks = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                tracks.append({
                    "xyxy": (x1, y1, x2, y2),
                    "conf": float(box.conf[0]),
                    "label": result.names[int(box.cls[0])],
                    "id": int(box.id[0]) if box.id is not None else -1,
                })

        # ---- lane perception ----
        t0 = time.perf_counter()
        lane_conf = lane_detector.detect(frame, [t["xyxy"] for t in tracks])
        lane_time += time.perf_counter() - t0

        lane_detector.draw(frame)

        # ---- association + trajectory prediction ----
        # Video time, not wall-clock: predictions describe the world in the
        # video, so they must not change with this laptop's frame rate.
        timestamp = frame_index / video_fps if video_fps else frame_index / 25.0

        t0 = time.perf_counter()
        for t in tracks:
            x1, y1, x2, y2 = t["xyxy"]
            t["lane"] = lane_detector.associate_vehicle(x1, y1, x2, y2)
            # Ground-contact point: bottom-centre of the box.
            predictor.update(t["id"], (x1 + x2) / 2.0, float(y2), timestamp, t["lane"])

        predictor.prune(timestamp)
        predictions = {p.track_id: p for p in predictor.predict_all(timestamp)}
        predict_time += time.perf_counter() - t0

        # ---- collision risk ----
        # Reuses the lane labels and predictions computed above; nothing is
        # recomputed here.
        t0 = time.perf_counter()
        risks = risk_analyzer.assess(tracks, predictions, lane_detector, timestamp)
        risk_time += time.perf_counter() - t0

        # ---- visualization ----
        predictor.draw_predictions(frame, list(predictions.values()), LANE_COLORS)
        for t in tracks:
            assessment = risks.get(int(t["id"]))
            if assessment is None:
                # Untracked detection (no ByteTrack id): draw plainly, no risk.
                x1, y1, x2, y2 = t["xyxy"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
                continue
            cv2.circle(frame, ((t["xyxy"][0] + t["xyxy"][2]) // 2, t["xyxy"][3]),
                       4, (0, 0, 255), -1)
            risk_analyzer.draw_vehicle_risk(frame, t, assessment)
        risk_analyzer.draw_alert_banner(frame, list(risks.values()))

        # ---- status overlay ----
        elapsed = time.perf_counter() - loop_start
        if lane_conf >= 0.50:
            lane_status = f"LANE OK {lane_conf:.2f}"
        elif lane_conf >= lane_detector.MIN_ASSOC_CONF:
            lane_status = f"LANE LOW CONFIDENCE {lane_conf:.2f}"
        else:
            lane_status = f"LANE LOST {lane_conf:.2f}"

        n_high = sum(1 for a in risks.values() if a.risk_level == "HIGH")
        n_med = sum(1 for a in risks.values() if a.risk_level == "MEDIUM")

        overlay = [
            "AI PERCEPTION",
            f"Resolution: {width}x{height} @ {video_fps:.0f} FPS",
            f"Frame: {frame_index}/{total_frames}  Time: {frame_index / video_fps:.1f}s",
            f"Objects: {len(tracks)}  Tracks: {predictor.active_tracks}",
            lane_status,
            f"RISK  HIGH: {n_high}  MED: {n_med}",
            f"Pipeline FPS: {frame_index / elapsed:.1f}",
        ]
        for i, line in enumerate(overlay):
            cv2.putText(frame, line, (10, 30 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        if writer is not None:
            writer.write(frame)

        if not args.no_display:
            cv2.imshow("AI Perception - YOLO + ByteTrack + Lane", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Stopped by user.")
                break

    total = time.perf_counter() - loop_start
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    if frame_index:
        print("-" * 42)
        print(f"Frames processed : {frame_index}")
        print(f"YOLO + ByteTrack : {frame_index / yolo_time:6.1f} FPS "
              f"({1000 * yolo_time / frame_index:5.1f} ms/frame)")
        print(f"Lane detection   : {frame_index / lane_time:6.1f} FPS "
              f"({1000 * lane_time / frame_index:5.1f} ms/frame)")
        print(f"Prediction       : {frame_index / predict_time:6.1f} FPS "
              f"({1000 * predict_time / frame_index:5.1f} ms/frame)")
        print(f"Risk analysis    : {frame_index / risk_time:6.1f} FPS "
              f"({1000 * risk_time / frame_index:5.1f} ms/frame)")
        print(f"End-to-end       : {frame_index / total:6.1f} FPS")
    print("System shutdown complete.")


if __name__ == "__main__":
    main()
