import base64
import io

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from . import config


class ModelNotAvailable(RuntimeError):
    """Raised when a required checkpoint has not been trained / configured yet."""


def verdict(p_fake: float) -> dict:
    """Map a fake-probability to the 3-way label. Confidence = probability of the top class."""
    p = float(p_fake)
    if p >= config.FAKE_THRESHOLD:
        label, conf = "Likely Fake", p
    elif p <= config.REAL_THRESHOLD:
        label, conf = "Likely Real", 1 - p
    else:
        label, conf = "Uncertain", max(p, 1 - p)
    return {"label": label, "confidence": round(conf, 4), "fake_probability": round(p, 4)}


def load_image(data: bytes, max_side: int = 1024) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("File is not a valid image") from e
    img.thumbnail((max_side, max_side))
    return img


def crop_face(img: Image.Image) -> Image.Image:
    """Optional: crop the largest Haar-detected face (with margin). Returns img unchanged if none."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
    if len(faces) == 0:
        return img
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(0.25 * max(w, h))
    return img.crop((max(0, x - m), max(0, y - m), min(img.width, x + w + m), min(img.height, y + h + m)))


def heatmap_overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> str:
    """Blend a [0,1] CAM over the image; return a PNG data URL."""
    rgb = np.array(img)
    cam = cv2.resize(cam.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blend = np.uint8((1 - alpha) * rgb + alpha * heat)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(blend, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
