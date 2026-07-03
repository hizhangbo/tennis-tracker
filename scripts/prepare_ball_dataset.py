#!/usr/bin/env python3
"""Build a pseudo-labeled YOLO dataset for tennis ball fine-tuning."""

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

from src.video.reader import VideoReader

DATASET_DIR = ROOT / "datasets" / "tennis-ball"
DATA_YAML = DATASET_DIR / "data.yaml"
IMAGE_DIR = DATASET_DIR / "images" / "train"
LABEL_DIR = DATASET_DIR / "labels" / "train"


def _write_data_yaml() -> None:
    DATA_YAML.write_text(
        f"path: {DATASET_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/train\n"
        "names:\n"
        "  0: tennis_ball\n"
        "nc: 1\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare pseudo-labeled tennis ball dataset.")
    parser.add_argument("--video", default="assets/videos/1.mp4", help="Input video path.")
    parser.add_argument("--model", default="yolo26n.pt", help="Teacher model for pseudo labels.")
    parser.add_argument("--stride", type=int, default=5, help="Save every Nth frame.")
    parser.add_argument("--max-frames", type=int, default=300, help="Max labeled frames.")
    parser.add_argument("--conf", type=float, default=0.35, help="Min confidence for labels.")
    parser.add_argument("--imgsz", type=int, default=1280, help="Teacher inference size.")
    return parser


def _region_ok(x: float, y: float, width: int, height: int) -> bool:
    y_ratio = y / height
    x_ratio = x / width
    if y_ratio < 0.16 or y_ratio > 0.88:
        return False
    if x_ratio < 0.08 or x_ratio > 0.90:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video_path = ROOT / args.video if not Path(args.video).is_absolute() else Path(args.video)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    for old_image in IMAGE_DIR.glob("*.jpg"):
        old_image.unlink()
    for old_label in LABEL_DIR.glob("*.txt"):
        old_label.unlink()

    teacher = YOLO(args.model)
    saved = 0

    with VideoReader(video_path) as reader:
        for frame_idx, _, frame in reader.frames():
            if frame_idx % args.stride != 0:
                continue
            if saved >= args.max_frames:
                break

            results = teacher.predict(
                frame,
                classes=[32],
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )
            boxes = results[0].boxes if results else None
            if boxes is None or len(boxes) == 0:
                continue

            best_idx = int(boxes.conf.argmax())
            conf = float(boxes.conf[best_idx])
            if conf < args.conf:
                continue

            xywh = boxes.xywh[best_idx].tolist()
            x, y, w, h = xywh
            if w * h < 30 or min(w, h) < 4:
                continue
            if not _region_ok(x, y, frame.shape[1], frame.shape[0]):
                continue

            stem = f"{video_path.stem}_{frame_idx:06d}"
            image_path = IMAGE_DIR / f"{stem}.jpg"
            label_path = LABEL_DIR / f"{stem}.txt"

            cv2.imwrite(str(image_path), frame)

            x_norm = x / frame.shape[1]
            y_norm = y / frame.shape[0]
            w_norm = w / frame.shape[1]
            h_norm = h / frame.shape[0]
            label_path.write_text(f"0 {x_norm:.6f} {y_norm:.6f} {w_norm:.6f} {h_norm:.6f}\n")

            saved += 1

    print(f"Saved {saved} labeled frames to {DATASET_DIR}")
    _write_data_yaml()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
