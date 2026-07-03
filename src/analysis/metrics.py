import csv
from dataclasses import dataclass
from pathlib import Path

from src.core.context import FrameRecord


@dataclass
class TrackingMetrics:
    total_frames: int
    detected_frames: int
    tracked_frames: int
    model_frames: int
    roi_frames: int
    predicted_frames: int
    detection_ratio: float
    tracking_ratio: float
    max_consecutive_miss: int
    track_id_switches: int
    unique_track_ids: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "total_frames": self.total_frames,
            "detected_frames": self.detected_frames,
            "tracked_frames": self.tracked_frames,
            "model_frames": self.model_frames,
            "roi_frames": self.roi_frames,
            "predicted_frames": self.predicted_frames,
            "detection_ratio": round(self.detection_ratio, 4),
            "tracking_ratio": round(self.tracking_ratio, 4),
            "max_consecutive_miss": self.max_consecutive_miss,
            "track_id_switches": self.track_id_switches,
            "unique_track_ids": self.unique_track_ids,
        }


def _read_records(csv_path: Path) -> list[FrameRecord]:
    records: list[FrameRecord] = []
    with csv_path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            source = row.get("source") or ("model" if row["detected"] in {"1", "True", "true"} else "none")
            detected = str(row["detected"]).lower() in {"1", "true", "yes"}
            records.append(
                FrameRecord(
                    frame_idx=int(row["frame_idx"]),
                    timestamp_ms=float(row["timestamp_ms"]),
                    detected=detected,
                    x=float(row["x"]) if row["x"] else None,
                    y=float(row["y"]) if row["y"] else None,
                    w=float(row["w"]) if row["w"] else None,
                    h=float(row["h"]) if row["h"] else None,
                    conf=float(row["conf"]) if row["conf"] else None,
                    track_id=int(row["track_id"]) if row["track_id"] else None,
                    source=source,
                )
            )
    return records


def evaluate_tracking_csv(csv_path: str | Path) -> TrackingMetrics:
    records = _read_records(Path(csv_path))
    if not records:
        return TrackingMetrics(0, 0, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0)

    detected_frames = sum(1 for record in records if record.detected)
    tracked_frames = sum(1 for record in records if record.source != "none")
    model_frames = sum(1 for record in records if record.source == "model")
    roi_frames = sum(1 for record in records if record.source == "roi")
    predicted_frames = sum(1 for record in records if record.source == "predicted")

    max_miss = 0
    current_miss = 0
    switches = 0
    previous_track_id: int | None = None
    track_ids: set[int] = set()

    for record in records:
        if record.source != "none":
            current_miss = 0
            if record.track_id is not None:
                track_ids.add(record.track_id)
                if previous_track_id is not None and record.track_id != previous_track_id:
                    switches += 1
                previous_track_id = record.track_id
        else:
            current_miss += 1
            max_miss = max(max_miss, current_miss)

    total = len(records)
    detection_ratio = detected_frames / total if total else 0.0
    tracking_ratio = tracked_frames / total if total else 0.0

    return TrackingMetrics(
        total_frames=total,
        detected_frames=detected_frames,
        tracked_frames=tracked_frames,
        model_frames=model_frames,
        roi_frames=roi_frames,
        predicted_frames=predicted_frames,
        detection_ratio=detection_ratio,
        tracking_ratio=tracking_ratio,
        max_consecutive_miss=max_miss,
        track_id_switches=switches,
        unique_track_ids=len(track_ids),
    )


def format_metrics_report(metrics: TrackingMetrics, csv_path: Path) -> str:
    lines = [
        f"Tracking evaluation: {csv_path.name}",
        f"  total_frames:          {metrics.total_frames}",
        f"  model_detected:        {metrics.model_frames} ({metrics.detection_ratio:.2%} incl. roi: {metrics.detected_frames})",
        f"  roi_recovered:         {metrics.roi_frames}",
        f"  predicted_fill:        {metrics.predicted_frames}",
        f"  tracking_coverage:     {metrics.tracked_frames} ({metrics.tracking_ratio:.2%})",
        f"  max_consecutive_miss:  {metrics.max_consecutive_miss}",
        f"  track_id_switches:     {metrics.track_id_switches}",
        f"  unique_track_ids:      {metrics.unique_track_ids}",
    ]
    return "\n".join(lines)
