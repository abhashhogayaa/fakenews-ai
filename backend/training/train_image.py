"""Fine-tune ImageNet-pretrained ResNet18 on real/fake images.
Expected layout: DATA/{train,val,test}/{real,fake}/*.jpg
  python -m training.train_image --data-dir datasets/image --epochs 3
By default only layer4 + fc are trained (fast on CPU); use --full to fine-tune everything.
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from app import config
from app.image_service import EVAL_TF, MEAN, STD, ImageDetector, build_resnet18
from app.utils import crop_face
from training.metrics import compute_metrics, print_metrics, save_report

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ImageDS(Dataset):
    def __init__(self, root: Path, tf, limit: int = 0):
        self.items = []
        for label, cls in ((0, "real"), (1, "fake")):
            files = sorted(p for p in (root / cls).rglob("*") if p.suffix.lower() in EXTS)
            self.items += [(p, label) for p in (files[:limit] if limit else files)]
        if not self.items:
            raise SystemExit(f"No images found under {root}/(real|fake)")
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        if config.USE_FACE_CROP:
            img = crop_face(img)
        return self.tf(img), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="datasets/image")
    ap.add_argument("--out", default=str(config.IMAGE_MODEL_PATH))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--full", action="store_true", help="fine-tune all layers (use lr ~1e-4)")
    ap.add_argument("--max-per-class", type=int, default=0, help="limit images per class per split")
    a = ap.parse_args()
    root, dev = Path(a.data_dir), config.DEVICE

    train_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
                                   transforms.ColorJitter(0.1, 0.1), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    mk = lambda s, tf, lim=0: DataLoader(ImageDS(root / s, tf, lim), batch_size=a.batch_size, shuffle=(s == "train"), num_workers=0)
    tr, va = mk("train", train_tf, a.max_per_class), mk("val", EVAL_TF, a.max_per_class)

    model = build_resnet18(pretrained=True).to(dev)  # downloads ImageNet weights once
    if not a.full:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(("layer4", "fc"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    lossf = nn.CrossEntropyLoss()

    for ep in range(a.epochs):
        model.train()
        for step, (x, y) in enumerate(tr):
            loss = lossf(model(x.to(dev)), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 20 == 0:
                print(f"epoch {ep + 1}/{a.epochs} step {step}/{len(tr)} loss {loss.item():.4f}", flush=True)
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in va:
                ps += torch.softmax(model(x.to(dev)), 1)[:, 1].cpu().tolist(); ys += y.tolist()
        m = compute_metrics(ys, ps)
        print(f"epoch {ep + 1} validation F1 {m['f1']:.4f} acc {m['accuracy']:.4f}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out)
    print("Saved model to", a.out, "- now run: python -m training.evaluate --task image --data datasets/image/test")


if __name__ == "__main__":
    main()
