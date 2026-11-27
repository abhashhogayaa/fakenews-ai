"""Video analysis: sample N frames with OpenCV, score each with the image detector, rank suspicious frames."""
import cv2
import numpy as np
from PIL import Image

from . import config
from .image_service import ImageDetector
from .utils import verdict


def extract_frames(path: str, n: int) -> list[tuple[int, float | None, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open video (unsupported codec or corrupt file)")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if total <= 0:
        cap.release()
        raise ValueError("Could not determine frame count; try re-encoding to MP4 (H.264)")
    frames = []
    for i in np.unique(np.linspace(0, total - 1, n).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if ok:
            frames.append((int(i), (i / fps) if fps > 0 else None, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise ValueError("No frames could be decoded from this video")
    return frames


def analyze_video(detector: ImageDetector, path: str, n_frames: int | None = None, top_n: int = 3) -> dict:
    frames = extract_frames(path, n_frames or config.VIDEO_FRAMES)
    imgs = []
    for _, _, rgb in frames:
        im = Image.fromarray(rgb)
        im.thumbnail((640, 640))
        imgs.append(im)
    probs = np.array([detector.predict(im) for im in imgs])
    if config.VIDEO_AGG == "topk":
        agg = float(np.sort(probs)[-max(1, len(probs) // 4):].mean())
    else:
        agg = float(probs.mean())

    scores = [{"frame_index": f[0], "time_seconds": None if f[1] is None else round(f[1], 2),
               "fake_probability": round(float(p), 4)} for f, p in zip(frames, probs)]
    influential = []
    for j in np.argsort(-probs)[:top_n]:
        a = detector.analyze(imgs[j])
        influential.append({**scores[j], "overlay": a["overlay"]})

    evidence = [f"Frame {s['frame_index']}" + (f" (t={s['time_seconds']}s)" if s["time_seconds"] is not None else "")
                + f" scored {s['fake_probability']:.2f} fake probability" for s in influential]
    return {"modality": "video", **verdict(agg), "frames_analyzed": len(frames),
            "aggregation": config.VIDEO_AGG, "frame_scores": scores,
            "influential_frames": influential, "evidence": evidence, "warnings": []}
