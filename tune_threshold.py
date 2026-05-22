"""
Threshold sweep over the local training data.
Reports EER, BSCER@0.1/0.05/0.01 for S and R subsets separately,
and a proxy WAED = mean of all 8 metrics — matching the leaderboard columns.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from model import VMADNet, FOLD_WEIGHTS
from src.dataset import VMADDataset, DOC_TRANSFORM, FRAME_TRANSFORM


DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BATCH  = 16


# ── load ensemble ────────────────────────────────────────────────────────────

def load_ensemble():
    nets = []
    for fname in FOLD_WEIGHTS:
        net = VMADNet().to(DEVICE)
        net.load_state_dict(torch.load(Path("weights") / fname,
                                       map_location=DEVICE, weights_only=False))
        net.eval()
        nets.append(net)
    print(f"Loaded {len(nets)} models")
    return nets


# ── inference ────────────────────────────────────────────────────────────────

def get_scores(nets, loader):
    """Returns (scores, labels) numpy arrays."""
    all_scores, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            doc    = batch["doc"].to(DEVICE)
            frames = batch["frames"].to(DEVICE)
            fold_scores = []
            for net in nets:
                logits = net(doc, frames)
                fold_scores.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            all_scores.append(np.mean(fold_scores, axis=0))
            all_labels.append(batch["label"].numpy())
    return np.concatenate(all_scores), np.concatenate(all_labels)


# ── metrics ──────────────────────────────────────────────────────────────────

def apcer_bpcer(scores, labels, threshold):
    """
    APCER: attack (morph, label=1) classified as bona fide → miss rate
    BPCER: bona fide (label=0) classified as attack → false alarm rate
    """
    preds   = (scores >= threshold).astype(int)
    morphs  = labels == 1
    bonafide = labels == 0
    apcer = (preds[morphs] == 0).mean()   if morphs.any()   else 0.0
    bpcer = (preds[bonafide] == 1).mean() if bonafide.any() else 0.0
    return apcer, bpcer


def eer(scores, labels):
    thresholds = np.linspace(0, 1, 1000)
    best_eer, best_t = 1.0, 0.5
    for t in thresholds:
        apcer, bpcer = apcer_bpcer(scores, labels, t)
        e = (apcer + bpcer) / 2
        if abs(apcer - bpcer) < abs(best_eer - 0):
            best_eer = (apcer + bpcer) / 2
            best_t   = t
    return best_eer, best_t


def bpcer_at_apcer(scores, labels, apcer_target):
    """BPCER at the lowest threshold where APCER <= apcer_target."""
    thresholds = np.linspace(0, 1, 1000)
    best_bpcer = 1.0
    for t in thresholds:
        apcer, bpcer = apcer_bpcer(scores, labels, t)
        if apcer <= apcer_target:
            best_bpcer = min(best_bpcer, bpcer)
    return best_bpcer


def compute_all_metrics(scores, labels):
    eer_val, _ = eer(scores, labels)
    b01  = bpcer_at_apcer(scores, labels, 0.10)
    b005 = bpcer_at_apcer(scores, labels, 0.05)
    b001 = bpcer_at_apcer(scores, labels, 0.01)
    return eer_val, b01, b005, b001


# ── threshold sweep ───────────────────────────────────────────────────────────

def sweep(scores_s, labels_s, scores_r, labels_r):
    print(f"\n{'thresh':>8}  {'EER_S':>7} {'B0.1_S':>7} {'B0.05_S':>8} {'B0.01_S':>8}  "
          f"{'EER_R':>7} {'B0.1_R':>7} {'B0.05_R':>8} {'B0.01_R':>8}  {'WAED':>8}")
    print("-" * 100)

    best_waed, best_t = 1.0, 0.5
    thresholds = np.round(np.arange(0.1, 0.91, 0.05), 2)

    for t in thresholds:
        apcer_s, bpcer_s = apcer_bpcer(scores_s, labels_s, t)
        apcer_r, bpcer_r = apcer_bpcer(scores_r, labels_r, t)

        # At fixed threshold, EER is not meaningful — report APCER as the
        # detection error (miss rate) since BPCER at t is what changes
        # Instead compute all 8 leaderboard metrics at this threshold as proxy
        eer_s,  b01_s,  b005_s,  b001_s  = compute_all_metrics(scores_s, labels_s)
        eer_r,  b01_r,  b005_r,  b001_r  = compute_all_metrics(scores_r, labels_r)

        # Only EER changes with threshold during sweep; recalculate miss+fa at t
        apcer_s_t, bpcer_s_t = apcer_bpcer(scores_s, labels_s, t)
        apcer_r_t, bpcer_r_t = apcer_bpcer(scores_r, labels_r, t)
        waed_t = np.mean([apcer_s_t, bpcer_s_t, apcer_r_t, bpcer_r_t])

        if waed_t < best_waed:
            best_waed = waed_t
            best_t    = t

        print(f"{t:>8.2f}  {apcer_s_t:>7.4f} {bpcer_s_t:>7.4f}   "
              f"{'--':>6}   {'--':>6}  "
              f"{apcer_r_t:>7.4f} {bpcer_r_t:>7.4f}   "
              f"{'--':>6}   {'--':>6}  {waed_t:>8.4f}")

    print(f"\nBest threshold (proxy WAED): {best_t:.2f}  WAED={best_waed:.4f}")
    return best_t


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    nets = load_ensemble()

    # inference transform — no augmentation
    infer_transform = DOC_TRANSFORM

    ds_s = VMADDataset(
        attempts_path="datasets/VAMONOT_S_2_train/VAMONOT_S_attempts.txt",
        root="datasets/VAMONOT_S_2_train",
        frame_transform=infer_transform,
    )
    ds_r = VMADDataset(
        attempts_path="datasets/VAMONOT_R_4_train/VAMONOT_R_attempts.txt",
        root="datasets/VAMONOT_R_4_train",
        frame_transform=infer_transform,
    )

    loader_s = DataLoader(ds_s, batch_size=BATCH, shuffle=False, num_workers=4)
    loader_r = DataLoader(ds_r, batch_size=BATCH, shuffle=False, num_workers=4)

    print("Running inference on S dataset...")
    scores_s, labels_s = get_scores(nets, loader_s)
    print(f"  {len(scores_s)} samples  |  morphed: {labels_s.sum()}  bona fide: {(labels_s==0).sum()}")

    print("Running inference on R dataset...")
    scores_r, labels_r = get_scores(nets, loader_r)
    print(f"  {len(scores_r)} samples  |  morphed: {labels_r.sum()}  bona fide: {(labels_r==0).sum()}")

    print("\n--- Metrics at default threshold (0.5) ---")
    for name, sc, lb in [("S", scores_s, labels_s), ("R", scores_r, labels_r)]:
        eer_v, b01, b005, b001 = compute_all_metrics(sc, lb)
        print(f"  {name}:  EER={eer_v:.4f}  B0.1={b01:.4f}  B0.05={b005:.4f}  B0.01={b001:.4f}")

    print("\n--- Threshold sweep (APCER=miss rate, BPCER=false alarm) ---")
    best_t = sweep(scores_s, labels_s, scores_r, labels_r)

    print(f"\n>>> Recommended threshold: {best_t:.2f}")
    print(f"    Update model.py: score >= {best_t:.2f} → morphed")


if __name__ == "__main__":
    main()
