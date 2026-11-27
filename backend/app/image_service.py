"""Image detector: ResNet18 (label 1 = fake) with Grad-CAM on the 'fake' logit."""
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from . import config
from .utils import ModelNotAvailable, crop_face, heatmap_overlay

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EVAL_TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def build_resnet18(pretrained: bool = False) -> nn.Module:
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


class ImageDetector:
    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = device

    @classmethod
    def from_path(cls, path: Path) -> "ImageDetector":
        if not Path(path).exists():
            raise ModelNotAvailable(
                f"Image model not found at '{path}'. Train it (python -m training.train_image) "
                "or set IMAGE_MODEL_PATH to a ResNet18 state_dict (2 classes, label 1 = fake)."
            )
        model = build_resnet18()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return cls(model, config.DEVICE)

    def _prep(self, img: Image.Image) -> Image.Image:
        return crop_face(img) if config.USE_FACE_CROP else img

    @torch.no_grad()
    def predict(self, img: Image.Image) -> float:
        x = EVAL_TF(self._prep(img)).unsqueeze(0).to(self.device)
        return float(torch.softmax(self.model(x), dim=1)[0, 1])

    def analyze(self, img: Image.Image) -> dict:
        """Return P(fake) and a Grad-CAM overlay of regions that raise the 'fake' logit."""
        img = self._prep(img)
        x = EVAL_TF(img).unsqueeze(0).to(self.device).requires_grad_(True)
        store: dict = {}

        def fwd_hook(_m, _i, out):
            store["act"] = out
            out.register_hook(lambda g: store.__setitem__("grad", g))

        h = self.model.layer4.register_forward_hook(fwd_hook)
        try:
            with torch.enable_grad():
                logits = self.model(x)
                self.model.zero_grad()
                logits[0, 1].backward()
        finally:
            h.remove()
        p_fake = float(torch.softmax(logits.detach(), dim=1)[0, 1])
        act, grad = store["act"].detach()[0], store["grad"][0]
        weights = grad.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * act).sum(0))
        cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
        return {"fake_probability": p_fake, "overlay": heatmap_overlay(img, cam), "cam": cam}
