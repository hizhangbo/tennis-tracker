# Tennis Tracker — V1

Local Python validation for tennis ball tracking using **YOLO26n-P2** (small-object head).

## Requirements

- Python 3.10+
- Windows / macOS / Linux

## Setup

```bash
cd tennis-tracker
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

## Model: YOLO26n-P2

[YOLO26-P2](https://docs.ultralytics.com/models/yolo26/) adds a P2/4 detection head for small objects. **There is no official pretrained `yolo26n-p2.pt`** — you must fine-tune from `yolo26n.pt`:

```bash
# 1) Pseudo-label frames from your tennis video (teacher: yolo26n)
python scripts/prepare_ball_dataset.py --video assets/videos/1.mp4

# 2) Fine-tune P2 architecture
python scripts/train_p2.py --epochs 25 --imgsz 640

# Weights saved to: models/yolo26n-p2-tennis/weights/best.pt
```

`config/tracking.yaml` points to the fine-tuned weights (`classes: [0]` single-class ball).

## Run tracking

```bash
python scripts/run_tracking.py --video assets/videos/1.mp4
```

Or:

```bash
python -m src.main --video assets/videos/1.mp4 --out output
```

### Options

| Flag | Description |
|------|-------------|
| `--video` | Input video path (required) |
| `--out` | Output directory (default: `output/`) |
| `--config` | YAML config (default: `config/tracking.yaml`) |
| `--conf` | Override confidence threshold |
| `--imgsz` | Override inference size |
| `--no-video` | Skip annotated video |
| `--no-csv` | Skip per-frame CSV |

## Outputs

For `assets/videos/1.mp4`, results are written to `output/`:

- `1_tracking.csv` — per-frame ball position and track id
- `1_tracked.mp4` — annotated video with bbox and trail
- `1_metrics.txt` — basic detection statistics

## Evaluate CSV

```bash
python scripts/eval_tracking.py output/1_tracking.csv
python scripts/eval_tracking.py output/1_tracking.csv --json
```

Metrics:

- `detection_ratio` — share of frames with a detected ball
- `max_consecutive_miss` — longest gap without detection
- `track_id_switches` — track id changes between consecutive detections
- `unique_track_ids` — number of distinct track ids

## Configuration

Edit `config/tracking.yaml`:

```yaml
model: yolov8n.pt
classes: [32]      # COCO sports ball
conf: 0.12         # lower helps fast/blurred balls
imgsz: 1280        # higher resolution for small ball
trail_length: 30
motion_predict: true
max_predict_frames: 6
roi_search:
  enabled: true    # re-detect in predicted region when full frame misses
  expand_ratio: 4.0
```

### False positive control (single ball)

The pipeline enforces **one ball per frame** with motion gating:

- Only one detection per frame via `BallSelector` (no parallel ByteTrack IDs)
- Bootstrap requires 2 consecutive frames with real motion (rejects static background circles)
- Motion gate: only accepts detections near predicted trajectory
- Velocity check: rejects switching from fast ball to slow static objects (shoes, logos)
- Region masks: excludes scoreboard (top), shoes (bottom), and side edges
- Static hotspot blacklist for repeated false positives
- Stale track reset when locked onto a slow/static object for 25+ frames

Tune in `config/tracking.yaml` under `motion_gate`, `ball_shape`, `region`, `static_filter`.

### Fast ball tuning

If the ball is still missed during fast rallies:

1. Lower confidence: `--conf 0.08`
2. Increase inference size: `--imgsz 1280` (default) or `1920`
3. Widen ROI search in `config/tracking.yaml` (`expand_ratio: 5.0`)
4. Try a larger model: set `model: yolov8s.pt` in config

Overlay colors:

- Green = full-frame model detection
- Cyan = ROI recovery
- Orange circle = motion prediction fill

## Project layout

```
tennis-tracker/
├── assets/videos/       # sample input videos
├── config/tracking.yaml
├── output/              # generated results (gitignored)
├── scripts/
│   ├── run_tracking.py
│   └── eval_tracking.py
└── src/
    ├── analysis/        # metrics
    ├── core/            # config, pipeline
    ├── detector/        # YOLO wrapper
    ├── output/          # CSV writer
    ├── renderer/        # overlay drawing
    ├── tracker/         # frame record helpers
    └── video/           # read/write video
```

## V1 scope

- Local video file input
- Public YOLOv8n ball detection + ByteTrack tracking
- Annotated video and CSV export

Not included in V1: browser/WASM, WebRTC, rally counting, scoring, line calls.

## Next versions

- **V2**: Browser offline video + WebGPU/WASM + rally counting
- **V3**: Real-time WebRTC stream + same inference stack
