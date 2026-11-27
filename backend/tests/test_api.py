import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import routes
from app.main import app
from app.url_fetch import _check_host
from app.utils import ModelNotAvailable
from tests.helpers import make_avi, png_bytes, random_image_detector, tiny_text_detector

client = TestClient(app)
TEXT = "Local officials announced a new infrastructure plan on Tuesday after months of public debate."


@pytest.fixture
def detectors(monkeypatch):
    t, i = tiny_text_detector(), random_image_detector()
    monkeypatch.setattr(routes, "get_text_detector", lambda: t)
    monkeypatch.setattr(routes, "get_image_detector", lambda: i)
    return t, i


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_text_ok(detectors):
    r = client.post("/api/analyze/text", json={"text": TEXT})
    assert r.status_code == 200
    j = r.json()
    assert j["label"] in {"Likely Fake", "Likely Real", "Uncertain"}
    assert 0 <= j["fake_probability"] <= 1 and j["text_explanation"]["tokens"]


def test_text_validation():
    assert client.post("/api/analyze/text", json={"text": "short"}).status_code == 422


def test_missing_model_gives_503(monkeypatch):
    def boom():
        raise ModelNotAvailable("no model")
    monkeypatch.setattr(routes, "get_text_detector", boom)
    r = client.post("/api/analyze/text", json={"text": TEXT})
    assert r.status_code == 503 and "no model" in r.json()["detail"]


def test_image_ok_and_bad_file(detectors):
    r = client.post("/api/analyze/image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200 and r.json()["image_explanation"]["overlay"].startswith("data:image/png")
    bad = client.post("/api/analyze/image", files={"file": ("a.txt", b"not an image", "text/plain")})
    assert bad.status_code == 400


def test_video_ok_and_bad_ext(detectors, tmp_path):
    p = tmp_path / "v.avi"
    make_avi(str(p))
    r = client.post("/api/analyze/video", files={"file": ("v.avi", p.read_bytes(), "video/x-msvideo")})
    assert r.status_code == 200 and r.json()["influential_frames"]
    assert client.post("/api/analyze/video", files={"file": ("v.txt", b"x", "text/plain")}).status_code == 400


def test_url_ok(detectors, monkeypatch):
    monkeypatch.setattr(routes, "fetch_article", lambda url: ("Title", TEXT * 3))
    r = client.post("/api/analyze/url", json={"url": "https://example.com/a"})
    assert r.status_code == 200 and r.json()["source"]["title"] == "Title"


def test_url_blocks_private_hosts():
    with pytest.raises(ValueError):
        _check_host("http://127.0.0.1:8000/")
    with pytest.raises(ValueError):
        _check_host("file:///etc/passwd")


def test_multimodal_late_average(detectors, monkeypatch):
    class StubClip:
        def embed_text(self, t):
            return np.array([1.0, 0.0, 0.0])

        def embed_image(self, i):
            return np.array([0.0, 1.0, 0.0])

    monkeypatch.setattr(routes, "get_clip", lambda: StubClip())
    monkeypatch.setattr(routes, "get_fusion", lambda: None)
    r = client.post("/api/analyze/multimodal", data={"text": TEXT},
                    files={"file": ("a.png", png_bytes(), "image/png")})
    j = r.json()
    assert r.status_code == 200 and j["fusion_mode"] == "late_average"
    assert j["consistency"]["possible_mismatch"] is True  # orthogonal embeddings -> cosine 0
