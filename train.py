import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.metrics import classification_report, confusion_matrix
from model import VMADNet
from src.dataset import combined_dataset
import csv
from datetime import datetime
from src.ofiq_filter import sample_frames, OFIQ_MIN

from pathlib import Path


class FocalLoss(nn.Module):
    def __init__(self, gamma=1.0, alpha=0.75):
        super().__init__()
        self.gamma = gamma
        # alpha upweights the minority class (bona fide = 0, ~21% of data)
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        # alpha for bona fide (0), 1-alpha for morphed (1)
        alpha_t = torch.where(targets == 0, self.alpha, 1 - self.alpha)
        return (alpha_t * (1 - pt) ** self.gamma * ce).mean()


# --- config ---
BACKBONE = "efficientnet"
N_FRAMES = 8
EPOCHS   = 20
BATCH    = 8
LR       = 5e-5
PATIENCE = 15
SEED     = 42
K_FOLDS  = 5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_subject_folds(dataset, k=K_FOLDS):
    """Split subjects into k folds. Returns list of (train_idx, val_idx) pairs."""
    all_subjects = set()
    splits = []
    offset = 0
    for ds in dataset.datasets:
        subjects = ds.df["doc_subject"].unique().tolist()
        all_subjects.update(subjects)
        splits.append((offset, ds.df))
        offset += len(ds.df)

    all_subjects = sorted(all_subjects)
    fold_size    = len(all_subjects) // k
    folds        = [all_subjects[i * fold_size:(i + 1) * fold_size] for i in range(k)]
    # put leftover subjects into last fold
    if len(all_subjects) % k != 0:
        folds[-1].extend(all_subjects[k * fold_size:])

    result = []
    for fold_idx in range(k):
        val_subjects   = set(folds[fold_idx])
        train_subjects = set(all_subjects) - val_subjects

        train_idx, val_idx = [], []
        for offset, df in splits:
            for i, row in df.iterrows():
                global_idx = offset + list(df.index).index(i)
                if row["doc_subject"] in val_subjects:
                    val_idx.append(global_idx)
                else:
                    train_idx.append(global_idx)

        result.append((train_idx, val_idx, train_subjects, val_subjects))

    return result


def get_sampler(dataset, indices):
    labels = [dataset[i]["label"].item() for i in indices]
    class_counts = [labels.count(0), labels.count(1)]
    weights = [1.0 / class_counts[l] for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights))


def run_fold(fold_idx, dataset, train_idx, val_idx, device):
    set_seed(SEED)

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=BATCH,
        shuffle=True,
    )
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=BATCH, shuffle=False)

    model = VMADNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = FocalLoss(gamma=1.0, alpha=0.75)

    best_val_loss    = float("inf")
    patience_counter = 0
    best_preds, best_labels = [], []

    log_path = f"logs_{BACKBONE}_fold{fold_idx+1}.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    for epoch in range(EPOCHS):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for batch in train_loader:
            doc    = batch["doc"].to(device)
            frames = batch["frames"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(doc, frames)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += len(labels)

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        preds, true_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                doc    = batch["doc"].to(device)
                frames = batch["frames"].to(device)
                labels = batch["label"].to(device)
                logits = model(doc, frames)
                val_loss    += criterion(logits, labels).item()
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total   += len(labels)
                preds.extend(logits.argmax(1).cpu().tolist())
                true_labels.extend(labels.cpu().tolist())

        avg_val_loss   = val_loss / len(val_loader)
        avg_train_loss = train_loss / len(train_loader)
        train_acc      = correct / total
        val_acc        = val_correct / val_total

        print(
            f"  Epoch {epoch+1:02d}/{EPOCHS} | "
            f"train loss {avg_train_loss:.4f}  acc {train_acc:.3f} | "
            f"val loss {avg_val_loss:.4f}  acc {val_acc:.3f}"
        )

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, avg_train_loss, train_acc, avg_val_loss, val_acc])

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_preds, best_labels = preds, true_labels
            torch.save(model.state_dict(), f"vmad_{BACKBONE}_fold{fold_idx+1}_best.pth")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  → early stopping at epoch {epoch+1}")
                break

    return {"best_loss": best_val_loss, "preds": best_preds, "labels": best_labels}



def save_local_results(fold_results, all_labels, all_preds):
    from sklearn.metrics import confusion_matrix, classification_report
    import json

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, 
                                   target_names=["bona_fide", "morphed"], 
                                   output_dict=True)

    row = {
        "date":             datetime.now().strftime("%Y-%m-%d %H:%M"),
        "backbone":         BACKBONE,
        "n_frames":         N_FRAMES,
        "ofiq_min":         OFIQ_MIN,
        "lr":               LR,
        "epochs_run":       sum(len(f) for f in fold_results),
        "mean_val_loss":    round(float(np.mean([f["best_loss"] for f in fold_results])), 4),
        "std_val_loss":     round(float(np.std([f["best_loss"] for f in fold_results])), 4),
        "accuracy":         round(report["accuracy"], 4),
        "bona_fide_precision": round(report["bona_fide"]["precision"], 4),
        "bona_fide_recall":    round(report["bona_fide"]["recall"], 4),
        "bona_fide_f1":        round(report["bona_fide"]["f1-score"], 4),
        "morphed_precision":   round(report["morphed"]["precision"], 4),
        "morphed_recall":      round(report["morphed"]["recall"], 4),
        "morphed_f1":          round(report["morphed"]["f1-score"], 4),
        "cm_tn":            int(cm[0][0]),
        "cm_fp":            int(cm[0][1]),
        "cm_fn":            int(cm[1][0]),
        "cm_tp":            int(cm[1][1]),
        "notes":            "",
    }

    path = "results/local_results.csv"
    file_exists = Path(path).exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"\nSaved to {path}")
def train():
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}\n")

    dataset = combined_dataset(n_frames=N_FRAMES)
    folds   = get_subject_folds(dataset, k=K_FOLDS)

    all_preds, all_labels = [], []
    fold_results = []

    for fold_idx, (train_idx, val_idx, train_subjects, val_subjects) in enumerate(folds):
        print(f"{'='*60}")
        print(f"Fold {fold_idx+1}/{K_FOLDS}")
        print(f"  Val subjects  : {sorted(val_subjects)}")
        print(f"  Train samples : {len(train_idx)}  Val samples : {len(val_idx)}")

        result = run_fold(fold_idx, dataset, train_idx, val_idx, device)
        fold_results.append(result)
        all_preds.extend(result["preds"])
        all_labels.extend(result["labels"])

        print(f"  Best val loss : {result['best_loss']:.4f}")

    print(f"\n{'='*60}")
    print(f"K-Fold Results ({K_FOLDS} folds)")
    print(f"Mean val loss : {np.mean([f['best_loss'] for f in fold_results]):.4f} ± {np.std([f['best_loss'] for f in fold_results]):.4f}")
    print(f"\nAggregated confusion matrix (all folds):")
    print(confusion_matrix(all_labels, all_preds))
    print("\nAggregated classification report:")
    print(classification_report(all_labels, all_preds, target_names=["bona_fide", "morphed"]))

    save_local_results(fold_results, all_labels, all_preds)

if __name__ == "__main__":
    train()