# Research notes

Fill this in with **your own measured results** — nothing here is pre-populated on purpose.

## Experiment log (template)
| Date | Task | Data (split sizes) | Model / settings | Acc | P | R | F1 | ROC-AUC | Notes |
|---|---|---|---|---|---|---|---|---|---|

Metrics come from `backend/reports/*.json` (written by training and `python -m training.evaluate`).

## Method summary
- **Text**: DistilRoBERTa fine-tuned (2 classes). Explanation: leave-one-word-out occlusion (a perturbation attribution closely related to SHAP/LIME).
- **Image**: ResNet18, Grad-CAM on layer4 w.r.t. the "fake" logit.
- **Video**: 8–16 uniformly sampled frames → image model; mean (or top-25%) aggregation; top-3 frames get Grad-CAM.
- **Multimodal**: frozen CLIP ViT-B/32 embeddings; (a) cosine similarity as consistency signal; (b) MLP on [t, i, t·i, |t−i|].

## Ideas to extend (for a report)
Cross-dataset evaluation (train LIAR → test ISOT), calibration (reliability diagram / temperature scaling), threshold calibration for CLIP consistency, face-crop ablation (`USE_FACE_CROP`), temporal models for video.
