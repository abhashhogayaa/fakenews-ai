import os
import tempfile

import httpx
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import config
from .multimodal_service import cosine
from .registry import get_clip, get_fusion, get_image_detector, get_text_detector, optional, status
from .url_fetch import fetch_article
from .utils import load_image, verdict
from .video_service import analyze_video

router = APIRouter()
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class TextRequest(BaseModel):
    text: str = Field(min_length=10, max_length=20000)


class UrlRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


def _read_upload(f: UploadFile) -> bytes:
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = f.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File larger than {config.MAX_UPLOAD_MB} MB")
    return data


def _text_result(text: str) -> dict:
    det = get_text_detector()
    p = float(det.predict_proba([text])[0])
    exp = det.explain(text)
    n_words = len(text.split())
    warnings = []
    if n_words < 30:
        warnings.append("Very short text: predictions are less reliable.")
    if n_words > det.max_len * 0.75:
        warnings.append(f"Model reads roughly the first {det.max_len} tokens only.")
    if exp["explained_words"] < n_words:
        warnings.append(f"Word importance computed on the first {exp['explained_words']} words only.")
    evidence = []
    if exp["top_fake"]:
        evidence.append("Words pushing toward fake: " + ", ".join(t["token"] for t in exp["top_fake"][:5]))
    if exp["top_real"]:
        evidence.append("Words pushing toward real: " + ", ".join(t["token"] for t in exp["top_real"][:5]))
    return {"modality": "text", **verdict(p), "text_explanation": exp, "evidence": evidence, "warnings": warnings}


@router.get("/health")
def health():
    return {"status": "ok", **status()}


@router.post("/api/analyze/text")
def analyze_text(req: TextRequest):
    return _text_result(req.text)


@router.post("/api/analyze/url")
def analyze_url(req: UrlRequest):
    get_text_detector()  # fail fast with 503 if model missing, before any network fetch
    try:
        title, text = fetch_article(req.url)
    except (ValueError, httpx.HTTPError) as e:
        raise HTTPException(400, f"Could not fetch article: {e}")
    res = _text_result((title + ". " if title else "") + text[:20000])
    res["modality"] = "url"
    res["source"] = {"url": req.url, "title": title, "chars": len(text)}
    return res


@router.post("/api/analyze/image")
def analyze_image(file: UploadFile = File(...)):
    det = get_image_detector()
    try:
        img = load_image(_read_upload(file))
    except ValueError as e:
        raise HTTPException(400, str(e))
    a = det.analyze(img)
    return {"modality": "image", **verdict(a["fake_probability"]),
            "image_explanation": {"method": "Grad-CAM (layer4, 'fake' logit)", "overlay": a["overlay"]},
            "evidence": ["Warm regions in the heatmap raised the model's 'fake' score most."], "warnings": []}


@router.post("/api/analyze/video")
def analyze_video_endpoint(file: UploadFile = File(...)):
    det = get_image_detector()
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"Unsupported video type '{ext}'. Use one of {sorted(VIDEO_EXT)}")
    data = _read_upload(file)
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        return analyze_video(det, path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        os.unlink(path)


@router.post("/api/analyze/multimodal")
def analyze_multimodal(text: str = Form(..., min_length=10, max_length=20000), file: UploadFile = File(...)):
    try:
        img = load_image(_read_upload(file))
    except ValueError as e:
        raise HTTPException(400, str(e))
    clip = get_clip()
    t_emb, i_emb = clip.embed_text(text), clip.embed_image(img)
    sim = cosine(t_emb, i_emb)
    mismatch = sim < config.CONSISTENCY_THRESHOLD
    consistency = {"clip_similarity": round(sim, 4), "threshold": config.CONSISTENCY_THRESHOLD,
                   "possible_mismatch": mismatch,
                   "note": "Zero-shot CLIP cosine similarity. The threshold is a heuristic; calibrate it on your data."}

    text_det, img_det, fusion = optional(get_text_detector), optional(get_image_detector), get_fusion()
    result = {"modality": "multimodal", "consistency": consistency, "warnings": [], "evidence": []}
    comps = {}
    if text_det:
        comps["text_fake_probability"] = round(float(text_det.predict_proba([text])[0]), 4)
        result["text_explanation"] = text_det.explain(text)
    if img_det:
        a = img_det.analyze(img)
        comps["image_fake_probability"] = round(a["fake_probability"], 4)
        result["image_explanation"] = {"method": "Grad-CAM (layer4, 'fake' logit)", "overlay": a["overlay"]}
    result["components"] = comps

    if fusion:
        p, mode = fusion.predict(t_emb, i_emb), "fusion_mlp"
    elif comps:
        p, mode = sum(v for v in comps.values()) / len(comps), "late_average"
        result["warnings"].append("Fusion MLP not trained: verdict is the average of the available text/image detectors.")
    else:
        get_text_detector()  # raises ModelNotAvailable -> 503 with instructions
        raise HTTPException(503, "No text, image or fusion model available.")
    result.update(verdict(p))
    result["fusion_mode"] = mode
    if mismatch:
        result["evidence"].append(f"Text and image look semantically inconsistent (CLIP similarity {sim:.3f} < {config.CONSISTENCY_THRESHOLD}).")
    else:
        result["evidence"].append(f"Text and image appear semantically consistent (CLIP similarity {sim:.3f}).")
    for k, v in comps.items():
        result["evidence"].append(f"{k.replace('_', ' ')}: {v:.2f}")
    return result
