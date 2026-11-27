"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _path(name: str, default: Path) -> Path:
    p = Path(os.getenv(name, str(default)))
    return p if p.is_absolute() else BACKEND_DIR / p


TEXT_MODEL_PATH = _path("TEXT_MODEL_PATH", Path("models/text"))
IMAGE_MODEL_PATH = _path("IMAGE_MODEL_PATH", Path("models/image/resnet18_fake.pt"))
FUSION_MODEL_PATH = _path("FUSION_MODEL_PATH", Path("models/fusion/fusion_mlp.pt"))
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")

DEVICE = os.getenv("DEVICE", "cpu")
FAKE_THRESHOLD = float(os.getenv("FAKE_THRESHOLD", "0.6"))   # p_fake >= this -> Likely Fake
REAL_THRESHOLD = float(os.getenv("REAL_THRESHOLD", "0.4"))   # p_fake <= this -> Likely Real
TEXT_MAX_LEN = int(os.getenv("TEXT_MAX_LEN", "128"))
EXPLAIN_MAX_WORDS = int(os.getenv("EXPLAIN_MAX_WORDS", "60"))
VIDEO_FRAMES = max(8, min(16, int(os.getenv("VIDEO_FRAMES", "12"))))
VIDEO_AGG = os.getenv("VIDEO_AGG", "mean")                   # "mean" or "topk"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
CONSISTENCY_THRESHOLD = float(os.getenv("CONSISTENCY_THRESHOLD", "0.20"))
USE_FACE_CROP = os.getenv("USE_FACE_CROP", "false").lower() == "true"
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")]
