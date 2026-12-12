"""Find weights already present on this machine."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
VISION_FILENAME = "vit_b_16-c867db91.pth"
POLICY_FILENAME = "ema_7.pt"


def require_model(filename):
    path = MODEL_DIR / filename
    if not path.is_file():
        raise ValueError(f"??? {path}???? python download_models.py?")
    return path


def resolve_checkpoint(explicit=None):
    if explicit is not None:
        if explicit.is_file():
            return explicit.resolve()
        raise ValueError(f"找不到权重文件 {explicit}")

    default = MODEL_DIR / "model.pt"
    if default.is_file():
        return default
    candidates = sorted(
        path for path in MODEL_DIR.glob("*")
        if path.is_file() and path.suffix.lower() in {".pt", ".pth"} and path.name.lower() != VISION_FILENAME
    )
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise ValueError("model 文件夹里有多个策略权重。把要用的改名为 model.pt，或把它拖到 BAT 上。")
    # Keep existing installations with the original default usable.
    legacy = ROOT / "models" / "ema_6.pt"
    if legacy.is_file():
        return legacy
    return require_model(POLICY_FILENAME)
