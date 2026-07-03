from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from src.video.frame import VideoMeta


class VideoReader:
    def __init__(self, video_path: str | Path) -> None:
        self.path = Path(video_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {self.path}")

        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.path}")

        self.meta = VideoMeta(
            path=str(self.path.resolve()),
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0,
            frame_count=int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        frame_idx = 0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break

            timestamp_ms = (frame_idx / self.meta.fps) * 1000.0
            yield frame_idx, timestamp_ms, frame
            frame_idx += 1

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
