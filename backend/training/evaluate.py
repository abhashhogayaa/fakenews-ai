"""Evaluate the deployed detectors on a held-out set (uses the exact app code path).
  python -m training.evaluate --task text   --data datasets/text/test.csv
  python -m training.evaluate --task image  --data datasets/image/test        # test/{real,fake}/*
  python -m training.evaluate --task fusion --data datasets/multimodal/pairs.csv
Metrics are computed at threshold 0.5 (the API additionally has an 'Uncertain' band).
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from app import config
from app.image_service import ImageDetector
from app.multimodal_service import ClipEmbedder, FusionDetector
from app.text_service import TextDetector
from training.metrics import compute_metrics, print_metrics, save_report

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["text", "image", "fusion"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-samples", type=int, default=0)
    a = ap.parse_args()

    if a.task == "text":
        df = pd.read_csv(a.data)
        if a.max_samples:
            df = df.sample(min(a.max_samples, len(df)), random_state=42)
        y, p = df.label.tolist(), TextDetector.from_path(config.TEXT_MODEL_PATH).predict_proba(df.text.astype(str).tolist())
    elif a.task == "image":
        det, y, p = ImageDetector.from_path(config.IMAGE_MODEL_PATH), [], []
        for label, cls in ((0, "real"), (1, "fake")):
            files = sorted(f for f in (Path(a.data) / cls).rglob("*") if f.suffix.lower() in EXTS)
            for f in (files[: a.max_samples] if a.max_samples else files):
                p.append(det.predict(Image.open(f).convert("RGB"))); y.append(label)
    else:
        df = pd.read_csv(a.data)
        if a.max_samples:
            df = df.head(a.max_samples)
        clip, fus, y, p = ClipEmbedder(config.CLIP_MODEL_NAME, config.DEVICE), FusionDetector.from_path(config.FUSION_MODEL_PATH), [], []
        for r in df.itertuples():
            img = Image.open(Path(a.data).parent / r.image_path).convert("RGB")
            p.append(fus.predict(clip.embed_text(str(r.text)), clip.embed_image(img))); y.append(int(r.label))

    m = compute_metrics(y, p)
    print_metrics(m)
    save_report(m, str(config.BACKEND_DIR / "reports" / f"{a.task}_eval"))
    print("Report written to backend/reports/")


if __name__ == "__main__":
    main()
