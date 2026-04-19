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

| Submission | Weights Used | WAED | S-EER | R-EER | S-BSCER@0.1 | R-BSCER@0.1 |
|---|---|---|---|---|---|---|
| submission_20260328_181611 | fold1 | 0.231 | 7.6% | 15.6% | 6.4% | 17.7% |
| submission_20260329_175523 | fold2 | **0.0985** | 12.7% | 0.45% | 16.67% | 0.0% |

Best so far: **submission_20260329_175523** (WAED 0.0985)

---

## What We've Tried
- EfficientNet-B0 with cross-attention, single fold → WAED 0.231
- Unfreezing last 4 blocks (was 2) + fold2 weights → WAED 0.0985, near-perfect R metrics

---

## What To Try Next (in order)

1. **Ensemble all 5 fold weights** — average softmax scores across folds 1-5 in `model.py`. No retraining needed.
2. **Threshold tuning** — sweep the decision threshold on val set to minimise WAED instead of using default 0.5.
3. **ViT-B/16 backbone** — weights already saved at `weights/vit_b16_pretrained.pth`. Replace EfficientNet in `model.py` and `train.py`.
4. **Bidirectional attention** — add frames→doc attention alongside doc→frames, concatenate both before classifier.
5. **More frames** — try 16 frames (S metrics still have room to improve).
6. **Focal loss** — replace CrossEntropyLoss to focus training on hard examples.

---

## How to Submit
1. Make changes on `dev`, merge PR to `main`
2. GitHub Actions auto-builds `submissions/submission_<timestamp>.zip`
3. Upload zip to Codabench
4. Optionally trigger `Save Submission Scores` workflow from Actions tab to log scores
