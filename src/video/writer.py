from pathlib import Path

import cv2

from src.video.frame import VideoMeta


class VideoWriter:
    def __init__(self, output_path: str | Path, meta: VideoMeta) -> None:
        self.path = Path(output_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            str(self.path),
            fourcc,
            meta.fps,
            (meta.width, meta.height),
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to create output video: {self.path}")

    def write(self, frame) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
