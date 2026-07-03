#!/usr/bin/env python3
"""Fine-tune YOLO26n-P2 on the tennis-ball dataset."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

DATA_YAML = ROOT / "datasets" / "tennis-ball" / "data.yaml"
OUTPUT_DIR = ROOT / "models" / "yolo26n-p2-tennis"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train YOLO26n-P2 for tennis ball detection.")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--pretrained", default="yolo26n.pt", help="Backbone pretrained weights.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not DATA_YAML.exists():
        print("Dataset not found. Run scripts/prepare_ball_dataset.py first.")
        return 1

    model = YOLO("yolo26n-p2.yaml")
    results = model.train(
        data=str(DATA_YAML),
        pretrained=args.pretrained,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(ROOT / "models"),
        name="yolo26n-p2-tennis",
        exist_ok=True,
        patience=10,
        workers=0,
    )

    best = OUTPUT_DIR / "weights" / "best.pt"
    print(f"Training complete. Best weights: {best}")
    print(f"Update config/tracking.yaml model to: models/yolo26n-p2-tennis/weights/best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
