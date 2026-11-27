"""Lazy model loading. Failed loads are not cached, so dropping a checkpoint in place needs no restart."""
from functools import lru_cache

from . import config
from .image_service import ImageDetector
from .multimodal_service import ClipEmbedder, FusionDetector
from .text_service import TextDetector
from .utils import ModelNotAvailable


@lru_cache(maxsize=1)
def get_text_detector() -> TextDetector:
    return TextDetector.from_path(config.TEXT_MODEL_PATH)


@lru_cache(maxsize=1)
def get_image_detector() -> ImageDetector:
    return ImageDetector.from_path(config.IMAGE_MODEL_PATH)


@lru_cache(maxsize=1)
def get_clip() -> ClipEmbedder:
    return ClipEmbedder(config.CLIP_MODEL_NAME, config.DEVICE)


@lru_cache(maxsize=1)
def _fusion() -> FusionDetector:
    return FusionDetector.from_path(config.FUSION_MODEL_PATH)


def get_fusion():
    try:
        return _fusion()
    except ModelNotAvailable:
        return None


def optional(getter):
    try:
        return getter()
    except ModelNotAvailable:
        return None


def status() -> dict:
    return {
        "text_model": (config.TEXT_MODEL_PATH / "config.json").exists(),
        "image_model": config.IMAGE_MODEL_PATH.exists(),
        "fusion_model": config.FUSION_MODEL_PATH.exists(),
        "clip_model_name": config.CLIP_MODEL_NAME,
        "device": config.DEVICE,
    }
