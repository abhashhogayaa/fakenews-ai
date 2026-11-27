"""Multimodal: frozen CLIP text/image embeddings -> (a) cosine consistency, (b) small fusion MLP (label 1 = fake)."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from . import config
from .utils import ModelNotAvailable


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


class ClipEmbedder:
    def __init__(self, name: str | None = None, device: str = "cpu"):
        from transformers import CLIPModel, CLIPProcessor

        name = name or config.CLIP_MODEL_NAME
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        self.device = device

    @staticmethod
    def _norm(t) -> np.ndarray:
        if hasattr(t, "pooler_output"):
            t = t.pooler_output
        v = t[0].cpu().numpy()
        return v / (np.linalg.norm(v) + 1e-8)

    @torch.no_grad()
    def embed_text(self, text: str) -> np.ndarray:
        enc = self.proc(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77)
        return self._norm(self.model.get_text_features(**{k: v.to(self.device) for k, v in enc.items()}))

    @torch.no_grad()
    def embed_image(self, img: Image.Image) -> np.ndarray:
        enc = self.proc(images=img, return_tensors="pt")
        return self._norm(self.model.get_image_features(pixel_values=enc["pixel_values"].to(self.device)))


class FusionHead(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 2))

    def forward(self, t: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([t, i, t * i, (t - i).abs()], dim=-1))


class FusionDetector:
    def __init__(self, head: FusionHead, device: str = "cpu"):
        self.head = head.to(device).eval()
        self.device = device

    @classmethod
    def from_path(cls, path: Path) -> "FusionDetector":
        if not Path(path).exists():
            raise ModelNotAvailable(f"Fusion model not found at '{path}'. Run python -m training.train_fusion.")
        head = FusionHead()
        head.load_state_dict(torch.load(path, map_location="cpu"))
        return cls(head, config.DEVICE)

    @torch.no_grad()
    def predict(self, t: np.ndarray, i: np.ndarray) -> float:
        tt = torch.from_numpy(t).float().unsqueeze(0).to(self.device)
        ii = torch.from_numpy(i).float().unsqueeze(0).to(self.device)
        return float(torch.softmax(self.head(tt, ii), dim=-1)[0, 1])
