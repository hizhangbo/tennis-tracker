from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "tracking.yaml"

SPORTS_BALL_CLASS_ID = 32
TENNIS_BALL_CLASS_ID = 0


@dataclass
class TrackingConfig:
    model: str = "models/yolo26n-p2-tennis/weights/best.pt"
    pretrained: str | None = "yolo26n.pt"
    classes: list[int] = field(default_factory=lambda: [TENNIS_BALL_CLASS_ID])
    conf: float = 0.12
    bootstrap_conf: float = 0.18
    iou: float = 0.45
    imgsz: int = 1280
    tracker: str = "bytetrack_tennis.yaml"
    trail_length: int = 30
    output_video: bool = True
    output_csv: bool = True
    motion_predict: bool = True
    max_predict_frames: int = 6
    stale_track_frames: int = 25
    roi_search_enabled: bool = True
    roi_expand_ratio: float = 3.0
    roi_min_crop_size: int = 128
    max_speed_px_per_frame: float = 100.0
    gate_margin: float = 1.8
    size_tolerance_min: float = 0.45
    size_tolerance_max: float = 2.2
    min_aspect_ratio: float = 0.65
    max_aspect_ratio: float = 1.55
    min_ball_area: float = 45.0
    max_ball_area: float = 2500.0
    min_ball_diameter: float = 5.0
    exclude_bottom_ratio: float = 0.88
    exclude_top_ratio: float = 0.16
    exclude_left_ratio: float = 0.08
    exclude_right_ratio: float = 0.90
    court_y_min: float = 0.18
    court_y_max: float = 0.78
    min_active_speed: float = 12.0
    max_static_speed: float = 5.0
    lock_frames: int = 2
    lock_distance_px: float = 120.0
    min_lock_motion_px: float = 8.0
    static_grid_size: int = 48
    static_min_hits: int = 8
    static_max_drift: float = 8.0
    selector_mode: str = "simple"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "TrackingConfig":
        config_path = Path(path) if path else DEFAULT_CONFIG_PATH
        if not config_path.exists():
            return cls()

        with config_path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}

        roi = data.get("roi_search") or {}
        gate = data.get("motion_gate") or {}
        shape = data.get("ball_shape") or {}
        region = data.get("region") or {}
        static = data.get("static_filter") or {}
        lock = data.get("track_lock") or {}

        return cls(
            model=data.get("model", cls.model),
            pretrained=data.get("pretrained", cls.pretrained),
            classes=data.get("classes", [TENNIS_BALL_CLASS_ID]),
            conf=float(data.get("conf", cls.conf)),
            bootstrap_conf=float(data.get("bootstrap_conf", cls.bootstrap_conf)),
            iou=float(data.get("iou", cls.iou)),
            imgsz=int(data.get("imgsz", cls.imgsz)),
            tracker=data.get("tracker", cls.tracker),
            trail_length=int(data.get("trail_length", cls.trail_length)),
            output_video=bool(data.get("output_video", cls.output_video)),
            output_csv=bool(data.get("output_csv", cls.output_csv)),
            motion_predict=bool(data.get("motion_predict", cls.motion_predict)),
            max_predict_frames=int(data.get("max_predict_frames", cls.max_predict_frames)),
            stale_track_frames=int(data.get("stale_track_frames", cls.stale_track_frames)),
            roi_search_enabled=bool(roi.get("enabled", cls.roi_search_enabled)),
            roi_expand_ratio=float(roi.get("expand_ratio", cls.roi_expand_ratio)),
            roi_min_crop_size=int(roi.get("min_crop_size", cls.roi_min_crop_size)),
            max_speed_px_per_frame=float(gate.get("max_speed_px_per_frame", cls.max_speed_px_per_frame)),
            gate_margin=float(gate.get("gate_margin", cls.gate_margin)),
            size_tolerance_min=float(gate.get("size_tolerance_min", cls.size_tolerance_min)),
            size_tolerance_max=float(gate.get("size_tolerance_max", cls.size_tolerance_max)),
            min_aspect_ratio=float(shape.get("min_aspect_ratio", cls.min_aspect_ratio)),
            max_aspect_ratio=float(shape.get("max_aspect_ratio", cls.max_aspect_ratio)),
            min_ball_area=float(shape.get("min_area", cls.min_ball_area)),
            max_ball_area=float(shape.get("max_area", cls.max_ball_area)),
            min_ball_diameter=float(shape.get("min_diameter", cls.min_ball_diameter)),
            exclude_bottom_ratio=float(region.get("exclude_bottom_ratio", cls.exclude_bottom_ratio)),
            exclude_top_ratio=float(region.get("exclude_top_ratio", cls.exclude_top_ratio)),
            exclude_left_ratio=float(region.get("exclude_left_ratio", cls.exclude_left_ratio)),
            exclude_right_ratio=float(region.get("exclude_right_ratio", cls.exclude_right_ratio)),
            court_y_min=float(region.get("court_y_min", cls.court_y_min)),
            court_y_max=float(region.get("court_y_max", cls.court_y_max)),
            min_active_speed=float(gate.get("min_active_speed", cls.min_active_speed)),
            max_static_speed=float(gate.get("max_static_speed", cls.max_static_speed)),
            lock_frames=int(lock.get("frames", cls.lock_frames)),
            lock_distance_px=float(lock.get("distance_px", cls.lock_distance_px)),
            min_lock_motion_px=float(lock.get("min_motion_px", cls.min_lock_motion_px)),
            static_grid_size=int(static.get("grid_size", cls.static_grid_size)),
            static_min_hits=int(static.get("min_hits", cls.static_min_hits)),
            static_max_drift=float(static.get("max_drift", cls.static_max_drift)),
            selector_mode=str(data.get("selector_mode", cls.selector_mode)),
        )
