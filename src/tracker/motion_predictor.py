from dataclasses import dataclass


@dataclass
class MotionState:
    x: float
    y: float
    vx: float
    vy: float
    w: float
    h: float
    frame_idx: int
    track_id: int | None = None


class MotionPredictor:
    """Constant-velocity predictor for fast-moving ball gap filling and ROI hints."""

    def __init__(self, max_predict_frames: int = 6, stale_frames: int = 25) -> None:
        self.max_predict_frames = max_predict_frames
        self.stale_frames = stale_frames
        self._state: MotionState | None = None
        self.missed_frames = 0
        self.low_motion_frames = 0

    @property
    def has_state(self) -> bool:
        return self._state is not None

    @property
    def last_size(self) -> tuple[float, float] | None:
        if self._state is None:
            return None
        return self._state.w, self._state.h

    @property
    def last_track_id(self) -> int | None:
        if self._state is None:
            return None
        return self._state.track_id

    @property
    def last_frame_idx(self) -> int | None:
        if self._state is None:
            return None
        return self._state.frame_idx

    @property
    def speed(self) -> float:
        if self._state is None:
            return 0.0
        return (self._state.vx**2 + self._state.vy**2) ** 0.5

    def _project(self, frame_idx: int) -> tuple[float, float, float, float] | None:
        if self._state is None:
            return None

        gap = frame_idx - self._state.frame_idx
        px = self._state.x + self._state.vx * gap
        py = self._state.y + self._state.vy * gap
        return px, py, self._state.w, self._state.h

    def update(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        frame_idx: int,
        track_id: int | None = None,
    ) -> None:
        if self._state is not None:
            gap = max(1, frame_idx - self._state.frame_idx)
            vx = (x - self._state.x) / gap
            vy = (y - self._state.y) / gap
        else:
            vx = 0.0
            vy = 0.0

        self._state = MotionState(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            w=w,
            h=h,
            frame_idx=frame_idx,
            track_id=track_id,
        )
        speed = (vx**2 + vy**2) ** 0.5
        if speed < 4.0:
            self.low_motion_frames += 1
        else:
            self.low_motion_frames = 0
        self.missed_frames = 0

    def is_stale(self) -> bool:
        return self.low_motion_frames >= self.stale_frames

    def predict(self, frame_idx: int) -> tuple[float, float, float, float] | None:
        projected = self._project(frame_idx)
        if projected is None:
            return None

        self.missed_frames += 1
        if self.missed_frames > self.max_predict_frames:
            self.reset()
            return None
        return projected

    def hint_position(self, frame_idx: int) -> tuple[float, float] | None:
        projected = self._project(frame_idx)
        if projected is None:
            return None
        return projected[0], projected[1]

    def reset(self) -> None:
        self._state = None
        self.missed_frames = 0
        self.low_motion_frames = 0
