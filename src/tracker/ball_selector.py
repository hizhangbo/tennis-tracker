from collections import defaultdict, deque
from dataclasses import dataclass, field

from src.core.config import TrackingConfig
from src.core.context import BallDetection
from src.tracker.motion_predictor import MotionPredictor


@dataclass
class _PendingLock:
    detection: BallDetection
    frames: int = 1


class StaticRegionFilter:
    """Blacklist grid cells where false positives repeatedly appear with little motion."""

    def __init__(self, grid_size: int, min_hits: int, max_drift: float) -> None:
        self.grid_size = grid_size
        self.min_hits = min_hits
        self.max_drift = max_drift
        self._hits: dict[tuple[int, int], deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=min_hits * 2)
        )
        self._blacklisted: set[tuple[int, int]] = set()

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return int(x // self.grid_size), int(y // self.grid_size)

    def record_rejection(self, x: float, y: float) -> None:
        cell = self._cell(x, y)
        self._hits[cell].append((x, y))
        if len(self._hits[cell]) < self.min_hits:
            return

        recent = list(self._hits[cell])[-self.min_hits :]
        cx = sum(p[0] for p in recent) / len(recent)
        cy = sum(p[1] for p in recent) / len(recent)
        max_dist = max(((px - cx) ** 2 + (py - cy) ** 2) ** 0.5 for px, py in recent)
        if max_dist <= self.max_drift:
            self._blacklisted.add(cell)

    def is_blacklisted(self, x: float, y: float) -> bool:
        return self._cell(x, y) in self._blacklisted


class BallSelector:
    """Pick exactly one ball detection that satisfies motion and scene constraints."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self.static_filter = StaticRegionFilter(
            grid_size=config.static_grid_size,
            min_hits=config.static_min_hits,
            max_drift=config.static_max_drift,
        )
        self._size_history: deque[tuple[float, float]] = deque(maxlen=20)
        self._pending: _PendingLock | None = None

    def reset(self) -> None:
        self._size_history.clear()
        self._pending = None

    def _median_size(self) -> tuple[float, float] | None:
        if not self._size_history:
            return None
        widths = sorted(w for w, _ in self._size_history)
        heights = sorted(h for _, h in self._size_history)
        mid = len(widths) // 2
        return widths[mid], heights[mid]

    def _size_ok(self, detection: BallDetection) -> bool:
        w, h = detection.w, detection.h
        area = w * h

        if min(w, h) < self.config.min_ball_diameter:
            return False
        if area < self.config.min_ball_area or area > self.config.max_ball_area:
            return False

        aspect = w / max(h, 1e-6)
        if aspect < self.config.min_aspect_ratio or aspect > self.config.max_aspect_ratio:
            return False

        median = self._median_size()
        if median is None:
            return True

        mw, mh = median
        if w < mw * self.config.size_tolerance_min or w > mw * self.config.size_tolerance_max:
            return False
        if h < mh * self.config.size_tolerance_min or h > mh * self.config.size_tolerance_max:
            return False
        return True

    def _region_ok(
        self,
        detection: BallDetection,
        frame_height: int,
        frame_width: int | None = None,
    ) -> bool:
        y_ratio = detection.y / frame_height
        if y_ratio > self.config.exclude_bottom_ratio:
            return False
        if y_ratio < self.config.exclude_top_ratio:
            return False

        if frame_width is not None:
            x_ratio = detection.x / frame_width
            if x_ratio < self.config.exclude_left_ratio:
                return False
            if x_ratio > self.config.exclude_right_ratio:
                return False
        return True

    def _court_bonus(self, detection: BallDetection, frame_height: int) -> float:
        y_ratio = detection.y / frame_height
        if self.config.court_y_min <= y_ratio <= self.config.court_y_max:
            return 25.0
        return -15.0

    def _prefilter(
        self,
        candidates: list[BallDetection],
        frame_height: int,
        min_conf: float,
        frame_width: int | None = None,
    ) -> list[BallDetection]:
        filtered: list[BallDetection] = []
        for candidate in candidates:
            if candidate.conf < min_conf:
                continue
            if not self._region_ok(candidate, frame_height, frame_width):
                continue
            if self.static_filter.is_blacklisted(candidate.x, candidate.y):
                continue
            if not self._size_ok(candidate):
                continue
            filtered.append(candidate)
        return filtered

    def _score_candidate(
        self,
        candidate: BallDetection,
        hint_xy: tuple[float, float] | None,
        dist: float,
    ) -> float:
        if hint_xy is None:
            area = candidate.w * candidate.h
            roundness = 1.0 - abs(candidate.w - candidate.h) / max(candidate.w, candidate.h)
            return candidate.conf * 100.0 - area * 0.01 + roundness * 10.0

        return dist - candidate.conf * 80.0

    def _bootstrap_score(self, candidate: BallDetection, frame_height: int) -> float:
        area = candidate.w * candidate.h
        roundness = 1.0 - abs(candidate.w - candidate.h) / max(candidate.w, candidate.h)
        return (
            candidate.conf * 100.0
            - area * 0.01
            + roundness * 10.0
            + self._court_bonus(candidate, frame_height)
        )

    def select(
        self,
        candidates: list[BallDetection],
        motion: MotionPredictor,
        frame_idx: int,
        frame_height: int,
        frame_width: int | None = None,
    ) -> BallDetection | None:
        if not candidates:
            return None

        min_conf = (
            self.config.bootstrap_conf if not motion.has_state else self.config.conf
        )
        filtered = self._prefilter(candidates, frame_height, min_conf, frame_width)
        if not filtered:
            for candidate in candidates:
                if candidate.conf >= min_conf:
                    self.static_filter.record_rejection(candidate.x, candidate.y)
            return None

        if self.config.selector_mode == "simple":
            return self._simple_select(filtered, motion, frame_idx)

        if motion.has_state and motion.last_frame_idx is not None:
            hint = motion.hint_position(frame_idx)
            if hint is None:
                return None

            gap = max(1, frame_idx - motion.last_frame_idx)
            max_dist = self.config.max_speed_px_per_frame * gap * self.config.gate_margin
            hint_x, hint_y = hint

            gated: list[tuple[BallDetection, float]] = []
            last_speed = motion.speed

            for candidate in filtered:
                dist = ((candidate.x - hint_x) ** 2 + (candidate.y - hint_y) ** 2) ** 0.5
                if dist > max_dist:
                    self.static_filter.record_rejection(candidate.x, candidate.y)
                    continue

                implied_speed = dist / gap
                if last_speed > self.config.min_active_speed and implied_speed < self.config.max_static_speed:
                    self.static_filter.record_rejection(candidate.x, candidate.y)
                    continue

                gated.append((candidate, dist))

            if not gated:
                return None

            best, _ = min(
                gated,
                key=lambda item: self._score_candidate(item[0], hint, item[1]),
            )
            self._pending = None
            return best

        return self._bootstrap_select(filtered, frame_height)

    def _simple_select(
        self,
        filtered: list[BallDetection],
        motion: MotionPredictor,
        frame_idx: int,
    ) -> BallDetection | None:
        if motion.has_state and motion.last_frame_idx is not None:
            hint = motion.hint_position(frame_idx)
            if hint is not None:
                gap = max(1, frame_idx - motion.last_frame_idx)
                max_dist = self.config.max_speed_px_per_frame * gap * self.config.gate_margin
                hint_x, hint_y = hint
                gated: list[tuple[BallDetection, float]] = []
                for candidate in filtered:
                    dist = ((candidate.x - hint_x) ** 2 + (candidate.y - hint_y) ** 2) ** 0.5
                    if dist <= max_dist:
                        gated.append((candidate, dist))
                if gated:
                    return min(gated, key=lambda item: item[1])[0]

        return max(filtered, key=lambda c: c.conf)

    def _bootstrap_select(
        self,
        filtered: list[BallDetection],
        frame_height: int,
    ) -> BallDetection | None:
        if self._pending is not None:
            anchor = self._pending.detection
            matched = min(
                filtered,
                key=lambda c: (c.x - anchor.x) ** 2 + (c.y - anchor.y) ** 2,
            )
            dist = ((matched.x - anchor.x) ** 2 + (matched.y - anchor.y) ** 2) ** 0.5
            size_gap = abs(matched.w - anchor.w) + abs(matched.h - anchor.h)

            if dist < self.config.min_lock_motion_px:
                self.static_filter.record_rejection(matched.x, matched.y)
                self._pending = None
                return None

            if dist <= self.config.lock_distance_px and size_gap < 40:
                self._pending.frames += 1
                self._pending.detection = matched
                if self._pending.frames >= self.config.lock_frames:
                    locked = self._pending.detection
                    self._pending = None
                    return locked
                return None

            best = max(filtered, key=lambda c: self._bootstrap_score(c, frame_height))
            self._pending = _PendingLock(detection=best)
            return None

        best = max(filtered, key=lambda c: self._bootstrap_score(c, frame_height))
        self._pending = _PendingLock(detection=best)
        return None

    def accept(self, detection: BallDetection) -> None:
        self._size_history.append((detection.w, detection.h))

    def record_rejected(
        self,
        candidates: list[BallDetection],
        accepted: BallDetection | None,
    ) -> None:
        if accepted is None:
            for candidate in candidates:
                if candidate.conf >= self.config.conf:
                    self.static_filter.record_rejection(candidate.x, candidate.y)
            return

        for candidate in candidates:
            if candidate is accepted:
                continue
            if ((candidate.x - accepted.x) ** 2 + (candidate.y - accepted.y) ** 2) ** 0.5 > 30:
                self.static_filter.record_rejection(candidate.x, candidate.y)
