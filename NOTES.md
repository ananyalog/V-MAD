# V-MAD Project Notes

## What This Is
Competition submission for V-MAD 2026 @ IJCB (Video-based Morphing Attack Detection).  
Given a probe document image + short video, predict bona fide (0) or morphed (1).  
Submissions are evaluated on Codabench. Key metric: **WAED** (lower is better).

---

## Repo Structure
   
```
V-MAD/
├── model.py                  ← Codabench submission entry point (this is what gets zipped)
├── utils.py                  ← Frame loading utilities (from starter kit, don't break)
├── train.py                  ← K-fold training script
│
├── src/
│   ├── dataset.py            ← PyTorch Dataset (combines R4 + S2)
│   ├── parse_attempts.py     ← Parses attempts.txt from dataset
│   ├── ofiq_filter.py        ← OFIQ quality filtering + frame sampling
│   └── resolve_frames.py     ← Resolves frame paths from video root
│
├── scripts/
│   ├── save_pretrained.py    ← One-off: saves EfficientNet-B0 pretrained weights
│   └── save_pretrained_vit.py ← One-off: saves ViT-B/16 pretrained weights
│
├── weights/
│   ├── efficientnet_b0_pretrained.pth   ← Pretrained backbone (bundled in submission)
│   ├── vit_b16_pretrained.pth           ← Pretrained ViT (for future experiments)
│   ├── vmad_efficientnet_fold1_best.pth ← Trained fold weights (1-5)
│   ├── vmad_efficientnet_fold2_best.pth
│   ├── vmad_efficientnet_fold3_best.pth
│   ├── vmad_efficientnet_fold4_best.pth
│   └── vmad_efficientnet_fold5_best.pth
│
├── submissions/
│   ├── submission_<timestamp>.zip        ← Auto-built on merge to main
│   └── submission_<timestamp>/
│       ├── model.py                      ← Exact code snapshot for that submission
│       ├── utils.py
│       └── notes.md                      ← Scores + which weights were bundled
│
├── results/
│   ├── local_results.csv     ← Aggregated local training metrics across runs
│   ├── results.csv           ← Additional results log
│   └── kfold/                ← Per-fold training logs (loss/acc per epoch)
│
├── scores/
│   ├── scores_files/         ← Codabench score JSONs per submission
│   └── media/                ← Score screenshots
│
├── data/
│   ├── manifestR4.csv        ← File manifest for VAMONOT_R4 dataset
│   └── manifestS2.csv        ← File manifest for VAMONOT_S2 dataset
│
├── datasets/                 ← VAMONOT_R4 and VAMONOT_S2 training data (large, not in git)
├── starter-kit/              ← Official competition starter kit (git submodule)
└── DNU/                      ← Scratch/archive folder, ignore
```

---

## Current Model Architecture

- **Backbone:** EfficientNet-B0, last 4 blocks unfrozen
- **Fusion:** Cross-attention — document image (query) attends to video frames (keys/values)
- **Classifier:** Linear(1280→256) → ReLU → Dropout(0.3) → Linear(256→2)
- **Frames:** 8 frames sampled uniformly after OFIQ quality filtering (threshold 40)
- **Training:** 3-fold subject-based CV, Adam lr=5e-5, batch=8, early stopping patience=5

---

## Submission History

| Submission | Weights | WAED | EER (S) | B0.1 (S) | B0.05 (S) | B0.01 (S) | EER (R) | B0.1 (R) | B0.05 (R) | B0.01 (R) |
|---|---|---|---|---|---|---|---|---|---|---|
| submission_20260328_181611 | fold1 only | 0.231 | 7.6% | 6.4% | — | — | 15.6% | 17.7% | — | — |
| submission_20260329_175523 | fold2 only | 0.0985 | 12.7% | 16.67% | — | — | 0.45% | 0.0% | — | — |
| submission_20260426_234936 | CE folds 1–5 | 0.0279 | 3.79% | 3.85% | 3.85% | 15.38% | 0.0% | 0.0% | 0.0% | 0.0% |
| submission_20260427_213505_meta | CE folds 1–5 + FL fold2 | 0.0101 | 1.66% | 0.0% | 0.0% | 6.41% | 0.0% | 0.0% | 0.0% | 0.0% |
| submission_20260428_192436_meta2 | CE folds 1–5 + FL folds 1+2 | 0.0028 | 1.15% | 0.0% | 0.0% | 1.28% | 0.0% | 0.0% | 0.0% | 0.0% |
| submission_20260428_201447_meta3 | CE folds 1–5 + FL folds 1–4 | **0.0003** | 0.34% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| submission_20260428_210950_meta4 | CE folds 1–5 + FL folds 1–5 | 0.000337 | 0.34% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Best so far: **submission_20260428_201447_meta3** (WAED 0.0003) — 1st place on leaderboard.
meta4 (adding FL fold5) made no meaningful difference — FL fold5 was too noisy (val loss 0.1058) to add signal.

---

## What We've Tried
- EfficientNet-B0 + cross-attention, fold1 only → WAED 0.231
- Unfreezing last 4 blocks (was 2) + fold2 weights → WAED 0.0985, near-perfect R metrics
- Ensemble of all 5 fold weights → WAED 0.0279, R metrics perfect, S EER remaining bottleneck
- Focal loss gamma=2.0 + WeightedRandomSampler → did NOT submit. 3/5 folds collapsed (val acc oscillating between ~0.75 and ~0.25, predicting one class per epoch). Root cause: sampler already rebalances batches, focal loss then makes gradients too sparse — model gets stuck. Early stopping (patience=5) killed the folds before they recovered.
- Focal loss gamma=1.0, alpha=0.75, patience=15, no WeightedRandomSampler — trained successfully. All 5 folds converged. FL fold2 (val loss 0.0342) and FL fold1 (val loss 0.0406) are the best FL weights.
- Meta-ensemble (CE folds 1–5 + FL fold2) → WAED 0.0101, 1st place
- Meta-ensemble (CE folds 1–5 + FL folds 1+2) → WAED 0.0028, 1st place
- Meta-ensemble (CE folds 1–5 + FL folds 1–4) → WAED 0.0003, 1st place — best submission
- Meta-ensemble (CE folds 1–5 + FL folds 1–5) → WAED 0.000337 — no improvement, FL fold5 too noisy to add signal.
- TTA (5 augmentations × 9 models) → WAED 0.000337 — identical, augmentation doesn't help borderline S samples.
- Weighted ensemble (CE weight=1.0, FL weight=2.0) + TTA — in progress. FL models upweighted to push borderline S samples over the boundary.

---

## What To Try Next (in order)

1. **Focal loss retrain** — retrain all 5 folds with FocalLoss(gamma=2.0), ensemble and submit. In progress.
2. **ViT-B/16 backbone** — weights at `weights/vit_b16_pretrained.pth`. Replace EfficientNet in `model.py` and `train.py`.
3. **Bidirectional attention** — add frames→doc attention alongside doc→frames, concatenate both before classifier.
4. **More frames (16)** — S morphs may be more detectable with more temporal context.
5. **Label smoothing** — `CrossEntropyLoss(label_smoothing=0.1)` as alternative if focal loss doesn't move S EER.

---

## How to Submit
1. Make changes on `dev`, merge PR to `main`
2. GitHub Actions auto-builds `submissions/submission_<timestamp>.zip`
3. Upload zip to Codabench
4. Optionally trigger `Save Submission Scores` workflow from Actions tab to log scores
