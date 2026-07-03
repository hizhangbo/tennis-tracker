import argparse
import sys
from pathlib import Path

from src.core.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, TrackingConfig
from src.core.pipeline import TrackingPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track tennis ball in a local video using YOLOv8.",
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video file.",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "output"),
        help="Output directory for annotated video and CSV.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to tracking YAML config.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        help="Override detection confidence threshold.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        help="Override inference image size.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip writing annotated output video.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip writing per-frame CSV.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config = TrackingConfig.from_yaml(args.config)
    if args.conf is not None:
        config.conf = args.conf
    if args.imgsz is not None:
        config.imgsz = args.imgsz
    if args.no_video:
        config.output_video = False
    if args.no_csv:
        config.output_csv = False

    video_path = Path(args.video)
    if not video_path.is_absolute():
        candidate = PROJECT_ROOT / video_path
        if candidate.exists():
            video_path = candidate

    pipeline = TrackingPipeline(config)
    result = pipeline.run(video_path=video_path, output_dir=args.out)

    detection_ratio = (
        result.detected_frames / result.frame_count if result.frame_count else 0.0
    )
    tracking_ratio = (
        result.tracked_frames / result.frame_count if result.frame_count else 0.0
    )
    print(f"Processed: {result.video_path}")
    print(f"Frames: {result.frame_count}")
    print(f"Model detected: {result.detected_frames} ({detection_ratio:.2%})")
    print(f"Tracked (incl. predicted): {result.tracked_frames} ({tracking_ratio:.2%})")
    if result.csv_path:
        print(f"CSV: {result.csv_path}")
    if result.video_output_path:
        print(f"Video: {result.video_output_path}")
    print(f"Output dir: {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
