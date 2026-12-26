# Night-Time Collision Prediction

A Python and OpenCV pipeline for night-time dashcam video. It detects and tracks road users, estimates the ego lane, predicts where each object is heading, and rates its collision risk as LOW, MEDIUM or HIGH.

It uses a single uncalibrated camera, so the output is a relative risk score in image space. It is not a collision probability or a physical time-to-collision.

## How it works

```
video frame
  -> YOLO11n detection + ByteTrack tracking     src/detector.py
  -> lane detection and ego-lane estimate       src/lane.py
  -> constant-velocity trajectory prediction    src/predictor.py
  -> risk score, level and reason               src/risk.py
  -> annotated video                            src/video_input.py
```

**Lane detection.** A horizontal top-hat filter picks out narrow bright stripes. Detected vehicles are masked out first, because plates and tail lights otherwise dominate at night. The remaining pixels are warped to a bird's-eye view and fitted with a sliding-window search. Each boundary carries a confidence based on how much of its length is supported by evidence.

**Trajectory prediction.** Each track keeps up to 12 recent ground-contact points. A least-squares line gives its velocity in pixels per second, smoothed over time, and positions are extrapolated 0.5 to 3 seconds ahead. Time comes from the video, so predictions do not depend on processing speed.

**Risk scoring.** The score is a weighted sum that can be inspected factor by factor:

| Factor | Weight |
|---|---|
| Object is in the ego lane now | 0.26 |
| Predicted positions fall in the ego lane | 0.24 |
| Time until predicted lane conflict | 0.20 |
| Movement toward the ego-lane centre | 0.12 |
| Apparent size, position and growth | 0.10 |
| Prediction confidence | 0.05 |
| Persistence | 0.03 |

Three rules keep the warnings steady:

- Factors that cannot be measured are left out and the rest are reweighted, so "unknown" is never scored as "safe".
- HIGH needs three consecutive frames above the threshold, and a margin below it to clear.
- A new track with no motion estimate cannot be rated HIGH.

## Setup

Tests were last run on Python 3.12.

```bash
git clone https://github.com/444Nisco/collision-prediction.git
cd collision-prediction
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ultralytics downloads the `yolo11n.pt` weights on first use.

## Run

No footage is included in this repository. Supply your own dashcam video:

```bash
python -m src.video_input --video path/to/video.mp4
```

| Option | Purpose |
|---|---|
| `--save outputs/result.mp4` | Save the annotated video |
| `--no-display` | Run without a window and print timing for each stage |
| `--lane-every N` | Run lane detection every N frames |

Press `Q` to stop.

The lane geometry is set for one camera position. For another camera, adjust `SRC_FRACS`, the prior lane positions and the road region in `src/lane.py`, or the lane results will be unreliable.

## Tests

```bash
python -m tests.test_risk
```

This runs 14 scenarios covering lane entry from both sides, vehicles leaving the lane, noisy motion, lost lanes, warning flicker and track clean-up. They exercise the predictor and risk modules with synthetic tracks and a stand-in lane model. The detector and lane module have no automated tests yet.

## Limitations

- There is no depth estimate or metric calibration, so speeds are in pixels per second and distances are not measured.
- Risk weights and thresholds are engineering judgement. They have not been validated against labelled collision or near-miss data.
- Constant-velocity prediction is weak for braking, turning and long horizons.
- Lane geometry is specific to one camera and needs manual adjustment for others.

This is a learning and portfolio project, not a safety system.

## Related work

[multi-sensor-adas](https://github.com/444Nisco/multi-sensor-adas) adds LiDAR range to camera detections, which addresses the missing depth here.

## License

[MIT](LICENSE)
