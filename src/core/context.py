from dataclasses import dataclass, field
from collections import deque


@dataclass
class BallDetection:
    x: float
    y: float
    w: float
    h: float
    conf: float
    track_id: int | None = None
    source: str = "model"

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        x1 = int(self.x - self.w / 2)
        y1 = int(self.y - self.h / 2)
        x2 = int(self.x + self.w / 2)
        y2 = int(self.y + self.h / 2)
        return x1, y1, x2, y2


@dataclass
class FrameRecord:
    frame_idx: int
    timestamp_ms: float
    detected: bool
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None
    conf: float | None = None
    track_id: int | None = None
    source: str = "none"


@dataclass
class ProcessingContext:
    trail_length: int = 30
    trails: dict[int, deque[tuple[int, int]]] = field(default_factory=dict)

    def update_trail(self, track_id: int | None, center: tuple[int, int]) -> list[tuple[int, int]]:
        if track_id is None:
            return []

        trail = self.trails.setdefault(track_id, deque(maxlen=self.trail_length))
        trail.append(center)
        return list(trail)

    def reset(self) -> None:
        self.trails.clear()
