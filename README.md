# V-MAD 2026 — Video-based Morphing Attack Detection

Submission for the V-MAD Competition 2026 @ IJCB, organised by Mi-Biolab.

## Competition Status

**Ranked #1 - username thisisnunhere on CodaBench**. <br>
Conference paper published at at IJCB 2026 <br>
[Every Frame You Take: The Video-based Morphing Attack Detection Challenge](https://zenodo.org/records/24191717) <br>

## Task
Given a probe document image and a short video sequence acquired in an operational setting, determine whether the document is bona fide or morphed.

## Current Approach

Cross-modal attention between document image and video frames using a pretrained EfficientNet-B0 backbone.

- Document image and video frames are encoded independently through a shared EfficientNet-B0 backbone
- Cross-attention allows the document (query) to attend to all video frames (keys/values)
- The attended representation is passed to a binary classifier (`Linear(1280→256) → ReLU → Dropout(0.3) → Linear(256→2)`)
- Last 4 backbone blocks are fine-tuned, rest frozen
- 8 frames sampled uniformly per video after OFIQ quality filtering (threshold 40)
- Trained with 5-fold subject-based cross validation, Adam lr=5e-5, batch=8, early stopping patience=5
- Loss: Focal Loss (gamma=2.0) to focus training on hard examples
- Inference: ensemble average of softmax scores across all 5 fold weights

## Results

| Submission | Backbone | Ensemble | WAED | EER (S) | B0.1 (S) | B0.05 (S) | B0.01 (S) | EER (R) | B0.1 (R) | B0.05 (R) | B0.01 (R) |
|------------|----------|----------|------|---------|----------|----------|----------|---------|----------|----------|----------|
| submission_20260328_181611 | efficientnet_b0 | fold1 only | 0.231 | 7.6% | 6.4% | — | — | 15.6% | 17.7% | — | — |
| submission_20260329_175523 | efficientnet_b0 | fold2 only | 0.0985 | 12.7% | 16.67% | — | — | 0.45% | 0.0% | — | — |
| submission_20260426_234936 | efficientnet_b0 | CE folds 1–5 | 0.0279 | 3.79% | 3.85% | 3.85% | 15.38% | 0.0% | 0.0% | 0.0% | 0.0% |
| submission_20260427_213505_meta | efficientnet_b0 | CE folds 1–5 + FL fold2 | 0.0101 | 1.66% | 0.0% | 0.0% | 6.41% | 0.0% | 0.0% | 0.0% | 0.0% |
| submission_20260428_192436_meta2 | efficientnet_b0 | CE folds 1–5 + FL folds 1+2 | 0.0028 | 1.15% | 0.0% | 0.0% | 1.28% | 0.0% | 0.0% | 0.0% | 0.0% |
| submission_20260428_201447_meta3 | efficientnet_b0 | CE folds 1–5 + FL folds 1–4 | **0.0003** | 0.34% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| submission_20260428_210950_meta4 | efficientnet_b0 | CE folds 1–5 + FL folds 1–5 | 0.000337 | 0.34% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## What We've Tried

| Change | Effect |
|--------|--------|
| EfficientNet-B0 + cross-attention, single fold (fold1) | WAED 0.231 — baseline |
| Unfreeze last 4 blocks (was 2) + fold2 weights | WAED 0.0985 — big improvement on R metrics |
| Ensemble all 5 fold weights | WAED 0.0279 — currently 2nd on leaderboard, R metrics perfect |
| Focal loss gamma=2.0 + WeightedRandomSampler | Failed — 3/5 folds collapsed, did not submit |
| Focal loss gamma=1.0, alpha=0.75, patience=15 | All 5 folds converged — used in meta-ensembles |
| Meta-ensemble: CE folds 1–5 + FL fold2 | WAED 0.0101 — 1st place |
| Meta-ensemble: CE folds 1–5 + FL folds 1+2 | WAED 0.0028 — 1st place |
| Meta-ensemble: CE folds 1–5 + FL folds 1–4 | WAED 0.0003 — 1st place, best submission |
| Meta-ensemble: CE folds 1–5 + FL folds 1–5 | WAED 0.000337 — no gain, FL fold5 too noisy |
| TTA (5 augmentations × 9 models) | WAED 0.000337 — no gain, borderline S samples unaffected by augmentation |
| Weighted ensemble (CE×1.0, FL×2.0) + TTA | In progress |

## What To Try Next

Gap to 1st place (dragons, WAED 0.0182): their S metrics are perfect, ours aren't. Everything below targets S EER which is the remaining bottleneck. Our R metrics are already perfect.

| Priority | Approach | Notes |
|----------|----------|-------|
| 1 | **Focal loss retrain** | In progress — retrain all 5 folds, ensemble and submit |
| 2 | **ViT-B/16 backbone** | Weights saved at `weights/vit_b16_pretrained.pth`, swap in `model.py` + `train.py` |
| 3 | **Bidirectional attention** | Add frames→doc attention alongside doc→frames, concatenate both before classifier |
| 4 | **More frames (16)** | S morphs may be more detectable with more temporal context |
| 5 | **Label smoothing** | `CrossEntropyLoss(label_smoothing=0.1)` — alternative to focal loss if focal doesn't move S EER |

## Repository Structure
```
V-MAD/
├── model.py              ← Codabench submission entry point
├── utils.py              ← frame loading utilities (from starter kit)
├── train.py              ← k-fold training script
├── src/
│   ├── dataset.py        ← PyTorch Dataset
│   ├── parse_attempts.py ← attempts.txt parser
│   ├── ofiq_filter.py    ← OFIQ quality filter + frame sampler
│   └── resolve_frames.py ← frame path resolver
├── weights/              ← model weights
├── results/              ← local training logs and Codabench scores
├── scores/               ← Codabench score JSONs and result plots
├── logs/                 ← per-fold training logs
└── datasets/             ← VAMONOT_R4 and VAMONOT_S2 training data
```

## Training
```bash
python train.py
```

## Submission

Submissions are auto-built on merge to main via GitHub Actions and saved to `submissions/` with a timestamp. To log Codabench scores after submission, trigger the `Save Submission Scores` workflow manually from the Actions tab.

## Dependencies

See `requirements.txt`. Key dependencies: `torch`, `torchvision`, `pandas`, `numpy`, `Pillow`, `scikit-learn`.
