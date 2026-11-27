"""Train the fusion MLP on frozen CLIP embeddings. Cheap on CPU (embeddings are computed once).
CSV columns: image_path,text,label (1=fake). image_path is relative to the CSV's folder.
  python -m training.train_fusion --csv datasets/multimodal/pairs.csv
Public sources with image+text pairs: Fakeddit, NewsCLIPpings (mismatched pairs), MediaEval VMU. Download them yourself.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from app import config
from app.multimodal_service import ClipEmbedder, FusionHead
from training.metrics import compute_metrics, print_metrics, save_report


def embed_all(df: pd.DataFrame, base: Path, clip: ClipEmbedder):
    T, I, Y = [], [], []
    for k, r in enumerate(df.itertuples()):
        try:
            img = Image.open(base / r.image_path).convert("RGB")
        except Exception as e:
            print("skip", r.image_path, e)
            continue
        T.append(clip.embed_text(str(r.text))); I.append(clip.embed_image(img)); Y.append(int(r.label))
        if k % 100 == 0:
            print(f"embedded {k}/{len(df)}", flush=True)
    return (torch.tensor(np.array(T)), torch.tensor(np.array(I)), torch.tensor(Y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=str(config.FUSION_MODEL_PATH))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    df = pd.read_csv(a.csv).sample(frac=1, random_state=a.seed)
    if a.max_rows:
        df = df.head(a.max_rows)
    n = len(df)
    clip = ClipEmbedder(config.CLIP_MODEL_NAME, config.DEVICE)
    base = Path(a.csv).parent
    sets = {k: embed_all(v, base, clip) for k, v in
            {"train": df[: int(.8 * n)], "val": df[int(.8 * n): int(.9 * n)], "test": df[int(.9 * n):]}.items()}

    head = FusionHead()
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss()
    t, i, y = sets["train"]
    best, best_state = -1.0, None
    for ep in range(a.epochs):
        head.train()
        perm = torch.randperm(len(y))
        for s in range(0, len(y), 64):
            idx = perm[s:s + 64]
            loss = lossf(head(t[idx], i[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            vt, vi, vy = sets["val"]
            m = compute_metrics(vy.numpy(), torch.softmax(head(vt, vi), 1)[:, 1].numpy())
        if m["f1"] > best:
            best, best_state = m["f1"], {k: v.clone() for k, v in head.state_dict().items()}
        print(f"epoch {ep + 1} val F1 {m['f1']:.4f}")
    head.load_state_dict(best_state)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), a.out)

    head.eval()
    with torch.no_grad():
        tt, ti, ty = sets["test"]
        m = compute_metrics(ty.numpy(), torch.softmax(head(tt, ti), 1)[:, 1].numpy())
    print_metrics(m)
    save_report(m, str(config.BACKEND_DIR / "reports" / "fusion_metrics"))
    print("Saved model to", a.out)


if __name__ == "__main__":
    main()
