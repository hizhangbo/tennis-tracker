from dataclasses import dataclass
from pathlib import Path

from src.analysis.metrics import evaluate_tracking_csv, format_metrics_report
from src.core.config import TrackingConfig
from src.core.context import BallDetection, ProcessingContext
from src.detector.yolo_detector import YoloBallDetector
from src.output.csv_writer import CsvTrackingWriter
from src.renderer.overlay import TrackingOverlay
from src.tracker.ball_selector import BallSelector
from src.tracker.ball_tracker import detection_to_record
from src.tracker.motion_predictor import MotionPredictor
from src.video.reader import VideoReader
from src.video.writer import VideoWriter


@dataclass
class PipelineResult:
    video_path: Path
    output_dir: Path
    csv_path: Path | None
    video_output_path: Path | None
    frame_count: int
    detected_frames: int
    tracked_frames: int


class TrackingPipeline:
    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self.detector = YoloBallDetector(config)
        self.selector = BallSelector(config)
        self.context = ProcessingContext(trail_length=config.trail_length)
        self.overlay = TrackingOverlay(self.context)
        self.motion = MotionPredictor(
            max_predict_frames=config.max_predict_frames,
            stale_frames=config.stale_track_frames,
        )
        self._track_id = 1

    def _next_track_id(self) -> int:
        track_id = self._track_id
        self._track_id += 1
        return track_id

    def _collect_candidates(self, frame, frame_idx: int) -> list[BallDetection]:
        candidates = self.detector.detect_candidates(frame)

        if (
            self.config.roi_search_enabled
            and self.motion.has_state
            and self.motion.last_size is not None
        ):
            hint = self.motion.hint_position(frame_idx)
            if hint is not None:
                roi_candidates = self.detector.detect_roi_candidates(
                    frame,
                    hint[0],
                    hint[1],
                    self.motion.last_size[0],
                    self.motion.last_size[1],
                )
                candidates.extend(roi_candidates)

        return candidates

    def _resolve_detection(
        self,
        frame,
        frame_idx: int,
    ) -> BallDetection | None:
        frame_height = frame.shape[0]
        candidates = self._collect_candidates(frame, frame_idx)
        detection = self.selector.select(
            candidates,
            self.motion,
            frame_idx,
            frame_height,
            frame.shape[1],
        )
        self.selector.record_rejected(candidates, detection)

        if detection is not None:
            if detection.track_id is None:
                detection.track_id = self.motion.last_track_id or self._next_track_id()
            self.selector.accept(detection)
            self.motion.update(
                detection.x,
                detection.y,
                detection.w,
                detection.h,
                frame_idx,
                track_id=detection.track_id,
            )
            if self.motion.is_stale():
                self.motion.reset()
                self.selector.reset()
                return None
            return detection

        if not self.motion.has_state:
            return None

        if not self.config.motion_predict:
            self.motion.reset()
            self.selector.reset()
            return None

        predicted = self.motion.predict(frame_idx)
        if predicted is None:
            self.selector.reset()
            return None

        px, py, pw, ph = predicted
        return BallDetection(
            x=px,
            y=py,
            w=pw,
            h=ph,
            conf=0.0,
            track_id=self.motion.last_track_id,
            source="predicted",
        )

    def run(self, video_path: str | Path, output_dir: str | Path) -> PipelineResult:
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        stem = video_path.stem
        csv_path = output_dir / f"{stem}_tracking.csv" if self.config.output_csv else None
        video_output_path = output_dir / f"{stem}_tracked.mp4" if self.config.output_video else None

        detected_frames = 0
        tracked_frames = 0
        frame_count = 0

        csv_writer: CsvTrackingWriter | None = None
        video_writer: VideoWriter | None = None

        try:
            if csv_path:
                csv_writer = CsvTrackingWriter(csv_path)
            with VideoReader(video_path) as reader:
                if video_output_path:
                    video_writer = VideoWriter(video_output_path, reader.meta)

                for frame_idx, timestamp_ms, frame in reader.frames():
                    detection = self._resolve_detection(frame, frame_idx)
                    record = detection_to_record(frame_idx, timestamp_ms, detection)

                    if record.detected:
                        detected_frames += 1
                    if record.source != "none":
                        tracked_frames += 1

                    if csv_writer:
                        csv_writer.write(record)

                    if video_writer:
                        annotated = self.overlay.draw(frame, detection)
                        video_writer.write(annotated)

                    frame_count += 1
                    if frame_count % 100 == 0:
                        print(f"  processed {frame_count} frames...", flush=True)
        finally:
            if csv_writer:
                csv_writer.close()
            if video_writer:
                video_writer.close()

        if csv_path and csv_path.exists():
            metrics = evaluate_tracking_csv(csv_path)
            report_path = output_dir / f"{stem}_metrics.txt"
            report_path.write_text(
                format_metrics_report(metrics, csv_path) + "\n",
                encoding="utf-8",
            )

        return PipelineResult(
            video_path=video_path,
            output_dir=output_dir,
            csv_path=csv_path,
            video_output_path=video_output_path,
            frame_count=frame_count,
            detected_frames=detected_frames,
            tracked_frames=tracked_frames,
        )
