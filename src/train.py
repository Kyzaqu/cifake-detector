"""Train one model on the CIFAKE training split and select the best epoch on the validation split.

Example:
    python src/train.py --model simplecnn --out runs/simplecnn
    python src/train.py --model resnet18  --out runs/resnet18
    python src/train.py --model simplecnn --aug robust --out runs/simplecnn_robust
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from common import (ArrayDataset, CifakeTrainDataset, get_device, load_cache,  # noqa: E402
                    save_json, set_seed, worker_init_fn)
from models import build_model, count_params  # noqa: E402

# Per-model defaults (chosen for a single free Colab T4 GPU; all can be overridden on the CLI).
DEFAULTS = {
    "simplecnn": dict(epochs=20, lr=1e-3, weight_decay=5e-4, batch_size=256),
    "resnet18": dict(epochs=8, lr=3e-4, weight_decay=1e-4, batch_size=128),
}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, losses, n = [], 0.0, 0
    crit = nn.BCEWithLogitsLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses += crit(logits, y).item()
        n += len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs), losses / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(DEFAULTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=os.path.join("data", "cache", "cifake.npz"))
    ap.add_argument("--aug", default="basic", choices=["none", "basic", "robust"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-subset", type=int, default=0, help="use only N training images (0 = all)")
    ap.add_argument("--no-pretrained", action="store_true", help="ResNet-18 from random init")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    for k, v in DEFAULTS[args.model].items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    set_seed(args.seed)
    device = get_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    data = load_cache(args.cache)
    x_tr, y_tr = data["x_train"], data["y_train"]
    if args.train_subset:
        idx = np.random.default_rng(args.seed).permutation(len(y_tr))[: args.train_subset]
        x_tr, y_tr = x_tr[idx], y_tr[idx]

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(CifakeTrainDataset(x_tr, y_tr, args.aug), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, worker_init_fn=worker_init_fn, generator=g,
                              pin_memory=device.type == "cuda", drop_last=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(ArrayDataset(data["x_val"], data["y_val"]), batch_size=512, shuffle=False)
    y_val = data["y_val"]

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    crit = nn.BCEWithLogitsLoss()

    config = vars(args) | {"device": str(device), "params": count_params(model),
                           "n_train": int(len(y_tr)), "n_val": int(len(y_val))}
    save_json(config, os.path.join(args.out, "config.json"))
    print(f"Model {args.model}: {config['params']:,} params | device {device} | "
          f"train {len(y_tr)} val {len(y_val)}")

    history, best_auc, best_epoch = [], -1.0, -1
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot_loss, tot_correct, n = time.time(), 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(y)
            tot_correct += ((logits > 0).float() == y).sum().item()
            n += len(y)
        p_val, val_loss = predict(model, val_loader, device)
        pred = (p_val >= 0.5).astype(int)
        rec = {
            "epoch": epoch,
            "train_loss": tot_loss / n,
            "train_acc": tot_correct / n,
            "val_loss": val_loss,
            "val_acc": float((pred == y_val).mean()),
            "val_f1": float(f1_score(y_val, pred)),
            "val_auc": float(roc_auc_score(y_val, p_val)),
            "lr": sched.get_last_lr()[0],
            "epoch_time_s": time.time() - t0,
        }
        history.append(rec)
        improved = rec["val_auc"] > best_auc
        if improved:
            best_auc, best_epoch = rec["val_auc"], epoch
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
        print(f"[{epoch:02d}/{args.epochs}] train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} | "
              f"val loss {rec['val_loss']:.4f} acc {rec['val_acc']:.4f} F1 {rec['val_f1']:.4f} "
              f"AUC {rec['val_auc']:.4f} | {rec['epoch_time_s']:.0f}s{'  *best*' if improved else ''}")
        save_json(history, os.path.join(args.out, "history.json"))

    save_json({"best_epoch": best_epoch, "best_val_auc": best_auc,
               "total_train_time_s": time.time() - t_start}, os.path.join(args.out, "train_summary.json"))
    print(f"Best epoch {best_epoch} (val AUC {best_auc:.4f}). Checkpoint: {args.out}/best.pt")


if __name__ == "__main__":
    main()
