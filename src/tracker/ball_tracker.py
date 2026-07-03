from src.core.context import BallDetection, FrameRecord


def detection_to_record(
    frame_idx: int,
    timestamp_ms: float,
    detection: BallDetection | None,
) -> FrameRecord:
    if detection is None:
        return FrameRecord(
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            detected=False,
            source="none",
        )

    is_model = detection.source in {"model", "roi"}
    return FrameRecord(
        frame_idx=frame_idx,
        timestamp_ms=timestamp_ms,
        detected=is_model,
        x=detection.x,
        y=detection.y,
        w=detection.w,
        h=detection.h,
        conf=detection.conf,
        track_id=detection.track_id,
        source=detection.source,
    )
