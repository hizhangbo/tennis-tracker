from pathlib import Path

from ultralytics import YOLO

from src.core.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
P2_ARCH = "yolo26n-p2.yaml"
P2_PRETRAINED = "yolo26n.pt"
P2_FINETUNED = MODELS_DIR / "yolo26n-p2-tennis" / "weights" / "best.pt"


def resolve_model_path(model: str) -> str:
    path = Path(model)
    if path.is_absolute() and path.exists():
        return str(path)

    project_candidate = PROJECT_ROOT / path
    if project_candidate.exists():
        return str(project_candidate)

    return model


def load_yolo_model(model: str, pretrained: str | None = None) -> YOLO:
    """Load YOLO weights; transfer backbone weights when using P2 YAML."""
    model_path = resolve_model_path(model)
    pretrained_path = resolve_model_path(pretrained) if pretrained else None

    if model_path.endswith(".pt") and not Path(model_path).exists():
        if P2_FINETUNED.exists():
            return YOLO(str(P2_FINETUNED))
        if pretrained_path:
            yolo = YOLO(P2_ARCH)
            yolo.load(pretrained_path)
            return yolo
        return YOLO(P2_PRETRAINED)

    if model_path.endswith(".yaml") and pretrained_path:
        yolo = YOLO(model_path)
        yolo.load(pretrained_path)
        return yolo

    return YOLO(model_path)


def default_tracking_model() -> str:
    if P2_FINETUNED.exists():
        return str(P2_FINETUNED)
    return P2_ARCH
