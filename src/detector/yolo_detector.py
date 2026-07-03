from pathlib import Path
from typing import Literal

import numpy as np
from ultralytics import YOLO

from src.core.config import PROJECT_ROOT, TrackingConfig
from src.core.context import BallDetection
from src.detector.model_loader import load_yolo_model, resolve_model_path

DetectionSource = Literal["model", "roi", "predicted"]


def _clip_roi(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
    min_size: int,
) -> tuple[int, int, int, int]:
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)

    if x2 - x1 < min_size:
        center_x = (x1 + x2) // 2
        half = min_size // 2
        x1 = max(0, center_x - half)
        x2 = min(width, x1 + min_size)
        x1 = max(0, x2 - min_size)

    if y2 - y1 < min_size:
        center_y = (y1 + y2) // 2
        half = min_size // 2
        y1 = max(0, center_y - half)
        y2 = min(height, y1 + min_size)
        y1 = max(0, y2 - min_size)

    return x1, y1, x2, y2


class YoloBallDetector:
    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self.model = load_yolo_model(
            resolve_model_path(config.model),
            pretrained=config.pretrained,
        )

    def _parse_candidates(
        self,
        boxes,
        source: DetectionSource,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
    ) -> list[BallDetection]:
        if boxes is None or len(boxes) == 0:
            return []

        candidates: list[BallDetection] = []
        for idx in range(len(boxes)):
            xywh = boxes.xywh[idx].tolist()
            candidates.append(
                BallDetection(
                    x=float(xywh[0]) + offset_x,
                    y=float(xywh[1]) + offset_y,
                    w=float(xywh[2]),
                    h=float(xywh[3]),
                    conf=float(boxes.conf[idx]),
                    track_id=None,
                    source=source,
                )
            )
        return candidates

    def detect_candidates(
        self,
        frame: np.ndarray,
        conf: float | None = None,
    ) -> list[BallDetection]:
        results = self.model.predict(
            frame,
            classes=self.config.classes,
            conf=conf if conf is not None else self.config.conf,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            verbose=False,
        )
        if not results:
            return []
        return self._parse_candidates(results[0].boxes, source="model")

    def detect_roi_candidates(
        self,
        frame: np.ndarray,
        center_x: float,
        center_y: float,
        ball_w: float,
        ball_h: float,
    ) -> list[BallDetection]:
        height, width = frame.shape[:2]
        ball_size = max(ball_w, ball_h, 16.0)
        half = int(ball_size * self.config.roi_expand_ratio)
        x1, y1, x2, y2 = _clip_roi(
            int(center_x - half),
            int(center_y - half),
            int(center_x + half),
            int(center_y + half),
            width,
            height,
            self.config.roi_min_crop_size,
        )

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        results = self.model.predict(
            crop,
            classes=self.config.classes,
            conf=max(0.08, self.config.conf),
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            verbose=False,
        )
        if not results:
            return []

        return self._parse_candidates(
            results[0].boxes,
            source="roi",
            offset_x=float(x1),
            offset_y=float(y1),
        )

    def export_onnx(self, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.export(format="onnx", imgsz=self.config.imgsz)
        exported = Path(self.config.model).with_suffix(".onnx")
        if exported.exists() and exported != path:
            exported.replace(path)
        return path
