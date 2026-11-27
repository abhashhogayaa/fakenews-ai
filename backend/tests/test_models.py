import numpy as np
import torch

from app import config
from app.multimodal_service import FusionHead, cosine
from app.utils import verdict
from app.video_service import analyze_video, extract_frames
from training.metrics import compute_metrics
from tests.helpers import make_avi, png_bytes, random_image_detector, tiny_text_detector
from app.utils import load_image


def test_verdict_bands():
    assert verdict(0.9)["label"] == "Likely Fake"
    assert verdict(0.1)["label"] == "Likely Real"
    assert verdict(0.5)["label"] == "Uncertain"
    assert verdict(0.1)["confidence"] == 0.9
    assert config.REAL_THRESHOLD < config.FAKE_THRESHOLD


def test_cosine():
    a = np.array([1.0, 0.0])
    assert abs(cosine(a, a) - 1) < 1e-6
    assert abs(cosine(a, np.array([0.0, 1.0]))) < 1e-6


def test_text_predict_and_explain():
    det = tiny_text_detector()
    p = det.predict_proba(["a b c d", "breaking shocking news you will not believe"])
    assert p.shape == (2,) and ((p >= 0) & (p <= 1)).all()
    e = det.explain("scientists announce new results about the economy today")
    assert len(e["tokens"]) == 8 and all(np.isfinite(t["score"]) for t in e["tokens"])


def test_gradcam_output():
    det = random_image_detector()
    img = load_image(png_bytes())
    out = det.analyze(img)
    assert 0 <= out["fake_probability"] <= 1
    assert out["overlay"].startswith("data:image/png;base64,")
    assert out["cam"].min() >= 0 and out["cam"].max() <= 1.0 + 1e-6
    assert abs(out["fake_probability"] - det.predict(img)) < 1e-4


def test_video_frames_and_analysis(tmp_path):
    path = str(tmp_path / "v.avi")
    make_avi(path)
    frames = extract_frames(path, 8)
    assert 1 <= len(frames) <= 8
    res = analyze_video(random_image_detector(), path, n_frames=8)
    assert res["frames_analyzed"] == len(res["frame_scores"])
    assert len(res["influential_frames"]) == 3
    top = max(f["fake_probability"] for f in res["frame_scores"])
    assert res["influential_frames"][0]["fake_probability"] == top


def test_fusion_head_shape():
    out = FusionHead()(torch.randn(3, 512), torch.randn(3, 512))
    assert out.shape == (3, 2)


def test_metrics_known_values():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert m["accuracy"] == 0.5 and m["f1"] == 0.5
    assert abs(m["roc_auc"] - 0.75) < 1e-9
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]
