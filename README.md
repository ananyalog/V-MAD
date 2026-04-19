# V-MAD 2026 — Video-based Morphing Attack Detection

Submission for the V-MAD Competition 2026 @ IJCB, organised by Mi-Biolab.

## Task
Given a probe document image and a short video sequence acquired in an operational setting, determine whether the document is bona fide or morphed.

## Approach
Cross-modal attention between document image and video frames using a pretrained EfficientNet-B0 backbone.

- Document image and video frames are encoded independently through a shared EfficientNet-B0 backbone
- Cross-attention allows the document (query) to attend to all video frames (keys/values)
- The attended representation is passed to a binary classifier
- Last 2 backbone blocks are fine-tuned, rest frozen
- 8 frames sampled uniformly per video after OFIQ quality filtering (threshold 40)
- Trained with 5-fold subject-based cross validation

## Results

| Submission | Backbone | N Frames | WAED | S-EER | R-EER | S-BSCER@0.1 | R-BSCER@0.1 |
|------------|----------|----------|------|-------|-------|-------------|-------------|
| submission_v3 | efficientnet_b0 | 8 | 0.231 | 7.6% | 15.6% | 6.4% | 17.7% |
| submission_20260328_181611 | efficientnet_b0 | 8 | 0.231 | 7.6% | 15.6% | 6.4% | 17.7% |
| submission_20260329_175523 | efficientnet_b0 | 8 | 0.0985 | 12.7% | 0.45% | 16.67% | 0.0% |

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