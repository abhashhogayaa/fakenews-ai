"""Fine-tune distilroberta-base (pretrained) for fake/real. Plain PyTorch loop, CPU-friendly.
  python -m training.train_text --data-dir datasets/text --epochs 2 --max-train-samples 4000
"""
import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app import config
from app.text_service import TextDetector
from training.metrics import compute_metrics, print_metrics, save_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="datasets/text")
    ap.add_argument("--base-model", default="distilroberta-base")
    ap.add_argument("--out", default=str(config.TEXT_MODEL_PATH))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=config.TEXT_MAX_LEN)
    ap.add_argument("--max-train-samples", type=int, default=0, help="0 = use all (slow on CPU)")
    ap.add_argument("--max-test-samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    tr, va, te = (pd.read_csv(f"{a.data_dir}/{s}.csv") for s in ("train", "val", "test"))
    if a.max_train_samples:
        tr = tr.sample(min(a.max_train_samples, len(tr)), random_state=a.seed)
    if a.max_test_samples:
        te = te.sample(min(a.max_test_samples, len(te)), random_state=a.seed)

    tok = AutoTokenizer.from_pretrained(a.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.base_model, num_labels=2, id2label={0: "real", 1: "fake"}, label2id={"real": 0, "fake": 1})
    dev = config.DEVICE
    model.to(dev)

    def collate(batch):
        enc = tok([str(b[0]) for b in batch], padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([int(b[1]) for b in batch])
        return enc

    loader = DataLoader(list(zip(tr.text, tr.label)), batch_size=a.batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * total)) * max(0.0, 1 - s / total))

    for ep in range(a.epochs):
        model.train()
        for step, b in enumerate(loader):
            b = {k: v.to(dev) for k, v in b.items()}
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            if step % 20 == 0:
                print(f"epoch {ep + 1}/{a.epochs} step {step}/{len(loader)} loss {loss.item():.4f}", flush=True)
        det = TextDetector(model, tok, dev, a.max_len)
        v = compute_metrics(va.label, det.predict_proba(va.text.astype(str).tolist()))
        print(f"epoch {ep + 1} validation F1 {v['f1']:.4f} acc {v['accuracy']:.4f}")

    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    det = TextDetector(model, tok, dev, a.max_len)
    m = compute_metrics(te.label, det.predict_proba(te.text.astype(str).tolist()))
    print_metrics(m)
    save_report(m, str(config.BACKEND_DIR / "reports" / "text_metrics"))
    print("Saved model to", a.out)


if __name__ == "__main__":
    main()
