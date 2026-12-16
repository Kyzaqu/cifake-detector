"""Evaluate a trained run on the clean test set and on every modified copy of it.

    python src/evaluate.py --run runs/simplecnn

Writes into the run folder:
    metrics.json                  accuracy / precision / recall / F1 / ROC-AUC / confusion matrix per condition
    test_probs_clean.npy          per-image P(FAKE) on the clean test set
    fig_confusion_clean.png       confusion matrix (clean)
    fig_confusion_modified.png    confusion matrices for one mid-severity level of each modification
    fig_roc.png                   ROC curves: clean vs modified
    fig_examples_correct.png      representative correct predictions
    fig_examples_incorrect.png    most confident mistakes
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from common import CLASS_NAMES, ArrayDataset, get_device, load_cache, load_json, save_json  # noqa: E402
from models import build_model  # noqa: E402
from perturb import CONDITIONS, apply_condition  # noqa: E402

SHOWCASE = ["clean", "jpeg_q30", "blur_s1.0", "noise_0.05"]


def modified_test_set(x_test, name, cache_dir):
    """Build (or reuse) a modified copy of the test set so every model sees identical images."""
    path = os.path.join(cache_dir, f"test_{name}.npy")
    if os.path.exists(path):
        arr = np.load(path)
        if arr.shape == x_test.shape:
            return arr
    arr = apply_condition(x_test, name)
    np.save(path, arr)
    return arr


@torch.no_grad()
def predict_probs(model, x, y, device, bs=512):
    loader = DataLoader(ArrayDataset(x, y), batch_size=bs, shuffle=False)
    out = []
    for xb, _ in loader:
        out.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.concatenate(out)


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_fake": float(precision_score(y, pred, zero_division=0)),
        "recall_fake": float(recall_score(y, pred, zero_division=0)),
        "f1_fake": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "frac_predicted_fake": float(pred.mean()),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def plot_cm(ax, cm, title):
    cm = np.array(cm)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xticks([0, 1], [f"pred {c}" for c in CLASS_NAMES])
    ax.set_yticks([0, 1], [f"true {c}" for c in CLASS_NAMES])
    ax.set_title(title, fontsize=10)


def example_grid(x, y, p, idx, title, path):
    n = len(idx)
    cols = min(8, n) if n else 1
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.9 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(x[i], interpolation="nearest")
        ax.set_title(f"true {CLASS_NAMES[y[i]]}\nP(FAKE)={p[i]:.2f}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cache", default=os.path.join("data", "cache", "cifake.npz"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    args = ap.parse_args()

    cfg = load_json(os.path.join(args.run, "config.json"))
    device = get_device(args.device)
    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(torch.load(os.path.join(args.run, "best.pt"), map_location=device))
    model.eval()

    data = load_cache(args.cache)
    x_test, y_test = data["x_test"], data["y_test"]
    cache_dir = os.path.dirname(args.cache)

    results, probs = {}, {}
    for name in args.conditions:
        xm = modified_test_set(x_test, name, cache_dir)
        p = predict_probs(model, xm, y_test, device)
        probs[name] = p
        results[name] = metrics(y_test, p)
        r = results[name]
        print(f"{name:12s} acc {r['accuracy']:.4f}  F1 {r['f1_fake']:.4f}  AUC {r['roc_auc']:.4f}  "
              f"pred-FAKE {r['frac_predicted_fake']:.3f}")
    save_json(results, os.path.join(args.run, "metrics.json"))
    np.save(os.path.join(args.run, "test_probs_clean.npy"), probs["clean"])

    # Confusion matrices
    fig, ax = plt.subplots(figsize=(4, 3.6))
    plot_cm(ax, results["clean"]["confusion_matrix"], f"{cfg['model']} - clean test")
    fig.tight_layout(); fig.savefig(os.path.join(args.run, "fig_confusion_clean.png"), dpi=150); plt.close(fig)
    shown = [c for c in SHOWCASE if c in results]
    fig, axes = plt.subplots(1, len(shown), figsize=(3.8 * len(shown), 3.6), squeeze=False)
    for ax, c in zip(axes[0], shown):
        plot_cm(ax, results[c]["confusion_matrix"], c)
    fig.tight_layout(); fig.savefig(os.path.join(args.run, "fig_confusion_modified.png"), dpi=150); plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for c in shown:
        fpr, tpr, _ = roc_curve(y_test, probs[c])
        ax.plot(fpr, tpr, label=f"{c} (AUC {results[c]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate (REAL flagged as FAKE)"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC - {cfg['model']}", fontsize=10); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(args.run, "fig_roc.png"), dpi=150); plt.close(fig)

    # Representative correct / incorrect predictions (clean test set)
    p = probs["clean"]
    pred = (p >= 0.5).astype(int)
    rng = np.random.default_rng(0)
    correct = []
    for c in (0, 1):
        idx = np.where((pred == y_test) & (y_test == c))[0]
        correct += rng.choice(idx, size=min(8, len(idx)), replace=False).tolist()
    example_grid(x_test, y_test, p, correct, "Correct predictions (random sample, clean test)",
                 os.path.join(args.run, "fig_examples_correct.png"))
    wrong = []
    for c in (0, 1):
        idx = np.where((pred != y_test) & (y_test == c))[0]
        conf = np.abs(p[idx] - 0.5)
        wrong += idx[np.argsort(-conf)][:8].tolist()
    example_grid(x_test, y_test, p, wrong, "Most confident mistakes (clean test)",
                 os.path.join(args.run, "fig_examples_incorrect.png"))
    print(f"Saved metrics and figures to {args.run}")


if __name__ == "__main__":
    main()
