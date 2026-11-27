# Explainable Multimodal AI for Fake News & Deepfake Detection

Academic MVP. Detects potentially fake/manipulated **text, URLs, images, videos and text+image pairs**, and explains each verdict from real model outputs.
Output: **Likely Fake / Likely Real / Uncertain**, confidence, evidence, and an explanation (word importance, Grad-CAM, influential frames).

> **Honesty note:** this repo ships **no datasets and no trained weights**. Until you train (or point env vars at) models, the API returns HTTP 503 with instructions. Nothing is mocked. Results are probabilistic and depend entirely on the data you train on.

## Architecture

```
Next.js dashboard ──HTTP──▶ FastAPI (backend/app)
                              ├─ text  : DistilRoBERTa classifier  + leave-one-word-out token importance
                              ├─ url   : safe fetch (SSRF-guarded) → article text → text pipeline
                              ├─ image : ResNet18 classifier       + Grad-CAM (layer4, "fake" logit)
                              ├─ video : 8–16 sampled frames → ResNet18 → mean/top-k aggregate → Grad-CAM on top-3 frames
                              └─ multimodal : frozen CLIP ViT-B/32 embeddings
                                     ├─ cosine similarity → text–image inconsistency flag
                                     └─ fusion MLP on [t, i, t·i, |t−i|] → fake probability
```
Label convention everywhere: **1 = fake, 0 = real**. Verdict bands (env-configurable): `p ≥ 0.6` Likely Fake, `p ≤ 0.4` Likely Real, otherwise Uncertain.
Without a trained fusion MLP, `/api/analyze/multimodal` falls back to averaging the text and image detectors (reported as `fusion_mode: "late_average"`); the CLIP consistency check works with no training at all.

## Layout
```
frontend/            Next.js 14 + TypeScript + Tailwind dashboard
backend/app/         FastAPI app, services, config
backend/training/    prepare_data, train_text, train_image, train_fusion, evaluate, metrics
backend/models/      checkpoints go here (text/, image/, fusion/)
backend/datasets/    put data here (see datasets/README.md)
backend/tests/       pytest suite
research/            experiment log template & notes
```

## 1. Install
Requires Python 3.10+ and Node 18+. CPU-only is fine.
```bash
cd backend
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # smaller CPU wheels
pip install -r requirements-train.txt                    # inference-only: requirements.txt
cd ../frontend
npm install
cp .env.local.example .env.local
```

## 2. Datasets
See `backend/datasets/README.md`. Example (LIAR):
```bash
cd backend
python -m training.prepare_data --format liar --src datasets/raw/liar --out datasets/text
```
Images go in `datasets/image/{train,val,test}/{real,fake}/`. Multimodal pairs: `pairs.csv` with `image_path,text,label`.

## 3. Train (all fine-tune pretrained models; nothing from scratch)
Run from `backend/`.
```bash
# Text — DistilRoBERTa. Cap samples for CPU (e.g. 4000 ≈ tens of minutes depending on machine)
python -m training.train_text --data-dir datasets/text --epochs 2 --max-train-samples 4000

# Image — ResNet18, trains layer4+fc only by default (add --full to fine-tune all)
python -m training.train_image --data-dir datasets/image --epochs 3 --max-per-class 2000

# Fusion MLP — optional; trains on frozen CLIP embeddings
python -m training.train_fusion --csv datasets/multimodal/pairs.csv --max-rows 3000
```
The first run downloads pretrained weights from Hugging Face / torchvision (internet needed once). Checkpoints are saved to `models/…`.

## 4. Evaluate
Reports Accuracy, Precision, Recall, F1, ROC-AUC and a confusion matrix (JSON + PNG in `backend/reports/`). Training scripts also write one for their test split.
```bash
python -m training.evaluate --task text   --data datasets/text/test.csv
python -m training.evaluate --task image  --data datasets/image/test
python -m training.evaluate --task fusion --data datasets/multimodal/pairs.csv
```
Record your numbers in `research/README.md`. Metrics use threshold 0.5; the API additionally has an "Uncertain" band. Video has no separate benchmark: it reuses the image model, so evaluate on frame-level image data or your own labelled clips.

## 5. Run
```bash
# terminal 1
cd backend && uvicorn app.main:app --reload --port 8000     # docs: http://localhost:8000/docs
# terminal 2
cd frontend && npm run dev                                   # http://localhost:3000
```

## API
| Method & path | Input | Notes |
|---|---|---|
| `GET /health` | – | which checkpoints are present |
| `POST /api/analyze/text` | JSON `{text}` | word importance |
| `POST /api/analyze/url` | JSON `{url}` | public http(s) only |
| `POST /api/analyze/image` | multipart `file` | Grad-CAM overlay (PNG data URL) |
| `POST /api/analyze/video` | multipart `file` | per-frame scores + top-3 Grad-CAM frames |
| `POST /api/analyze/multimodal` | multipart `text`, `file` | CLIP consistency + fusion verdict |

All results include `label`, `confidence` (probability of the winning class), `fake_probability`, `evidence`, `warnings`.

## Configuration (environment variables)
See `backend/.env.example`: `TEXT_MODEL_PATH`, `IMAGE_MODEL_PATH`, `FUSION_MODEL_PATH`, `CLIP_MODEL_NAME`, `DEVICE`, `FAKE_THRESHOLD`, `REAL_THRESHOLD`, `TEXT_MAX_LEN`, `EXPLAIN_MAX_WORDS`, `VIDEO_FRAMES` (8–16), `VIDEO_AGG` (`mean`|`topk`), `MAX_UPLOAD_MB`, `CONSISTENCY_THRESHOLD`, `USE_FACE_CROP`, `CORS_ORIGINS`. Any compatible fine-tuned HF sequence-classification model (2 labels, index 1 = fake) can be dropped in via `TEXT_MODEL_PATH`. Set `NEXT_PUBLIC_API_URL` for the frontend.

## Tests
```bash
cd backend && pytest -q
```
Tests use tiny random-weight models and a stub tokenizer, so they run offline and check plumbing, shapes, ranges, error handling, SSRF guard and metric math — **not** detection accuracy.

## Limitations
- **No bundled models/data**; quality is whatever your training data gives. LIAR is short/noisy (expect modest scores); ISOT is easy and source-biased, so high ISOT scores overstate real-world performance. Test cross-dataset.
- Text models learn style/topic cues, not truth. They do **not** fact-check claims.
- Text is truncated to `TEXT_MAX_LEN` tokens (128 default); word importance covers only the first `EXPLAIN_MAX_WORDS` words and is perturbation-based (occlusion), not exact Shapley values.
- Image/video: ResNet18 frame-level classifier, no temporal modelling, no audio. Deepfake detectors generalise poorly across generators and compression; face-crop (`USE_FACE_CROP`) uses a basic Haar detector and must match between training and inference.
- Grad-CAM highlights what drove the score, which is not necessarily the manipulated region.
- CLIP consistency is zero-shot with a heuristic threshold (default 0.20): calibrate on your data. Mismatch ≠ fake (stock photos, abstract captions).
- Confidence scores are uncalibrated. URL extraction is simple (`<p>` tags); JS-rendered or paywalled pages fail.
- Intended for research/education, not for moderation or legal decisions.
