"""Offline test fixtures: tiny random-weight models. They test plumbing/shape/range, NOT detection quality."""
import io
import zlib

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import RobertaConfig, RobertaForSequenceClassification

from app.image_service import ImageDetector, build_resnet18
from app.text_service import TextDetector


class StubTokenizer:
    def __call__(self, texts, padding=True, truncation=True, max_length=32, return_tensors="pt"):
        ids = [[2 + zlib.crc32(w.encode()) % 990 for w in t.split()][:max_length] or [2] for t in texts]
        n = max(map(len, ids))
        input_ids = torch.tensor([x + [1] * (n - len(x)) for x in ids])
        return {"input_ids": input_ids, "attention_mask": (input_ids != 1).long()}


def tiny_text_detector() -> TextDetector:
    torch.manual_seed(0)
    cfg = RobertaConfig(vocab_size=1000, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=200, num_labels=2, pad_token_id=1)
    return TextDetector(RobertaForSequenceClassification(cfg), StubTokenizer(), "cpu", max_len=32)


def random_image_detector() -> ImageDetector:
    torch.manual_seed(0)
    return ImageDetector(build_resnet18(pretrained=False), "cpu")


def png_bytes(size=(96, 96)) -> bytes:
    arr = np.random.default_rng(0).integers(0, 255, (*size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def make_avi(path: str, n_frames: int = 40, size=(96, 96)) -> None:
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    rng = np.random.default_rng(0)
    for _ in range(n_frames):
        w.write(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    w.release()
