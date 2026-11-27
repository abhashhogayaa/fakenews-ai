"""Text detector: fine-tuned DistilRoBERTa/RoBERTa classifier (label 1 = fake) + occlusion token importance."""
from pathlib import Path

import numpy as np
import torch

from . import config
from .utils import ModelNotAvailable


class TextDetector:
    def __init__(self, model, tokenizer, device: str = "cpu", max_len: int | None = None):
        self.model = model.to(device).eval()
        self.tok = tokenizer
        self.device = device
        self.max_len = max_len or config.TEXT_MAX_LEN

    @classmethod
    def from_path(cls, path: Path) -> "TextDetector":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not (Path(path) / "config.json").exists():
            raise ModelNotAvailable(
                f"Text model not found at '{path}'. Train it (python -m training.train_text) "
                "or set TEXT_MODEL_PATH to a fine-tuned 2-class model (label 1 = fake)."
            )
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        return cls(model, tok, config.DEVICE)

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Return P(fake) for each text."""
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits
            out.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def explain(self, text: str, top_k: int = 8) -> dict:
        """Leave-one-word-out occlusion: score = P(fake | full) - P(fake | word removed).
        Positive = word pushes toward 'fake'; negative = toward 'real'. Real model outputs, no SHAP dependency."""
        words = text.split()[: config.EXPLAIN_MAX_WORDS]
        if len(words) < 2:
            return {"method": "occlusion", "explained_words": len(words), "tokens": [], "top_fake": [], "top_real": []}
        variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        p = self.predict_proba(variants)
        scores = p[0] - p[1:]
        tokens = [{"token": w, "score": round(float(s), 4)} for w, s in zip(words, scores)]
        fake = sorted([t for t in tokens if t["score"] > 0], key=lambda t: -t["score"])[:top_k]
        real = sorted([t for t in tokens if t["score"] < 0], key=lambda t: t["score"])[:top_k]
        return {"method": "leave-one-word-out occlusion", "explained_words": len(words),
                "base_fake_probability": round(float(p[0]), 4),
                "tokens": tokens, "top_fake": fake, "top_real": real}
