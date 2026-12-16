"""Read the CIFAKE image folders into one compact .npz cache and create the validation split.

Expected layout (as extracted from the Kaggle archive):
    data/cifake/train/REAL/*.jpg   data/cifake/train/FAKE/*.jpg
    data/cifake/test/REAL/*.jpg    data/cifake/test/FAKE/*.jpg

Steps
1. Load every image as 32x32 RGB uint8.
2. Hash pixel contents. Training images whose exact pixels also appear in the test set are
   dropped (avoids test leakage), and identical images inside the training set are grouped
   so that every copy lands in the same split (train or validation).
3. Stratified, group-aware validation split from the official training set (default 10%).
   The official test set is kept untouched as the held-out test set.
4. Save data/cache/cifake.npz and data/cache/data_summary.json (counts for the report).
"""
import argparse
import hashlib
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from common import CLASS_NAMES, save_json  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")


def load_split(root, split):
    xs, ys, paths = [], [], []
    for label, name in enumerate(CLASS_NAMES):
        d = os.path.join(root, split, name)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Missing folder {d}. See README for the expected layout.")
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(EXTS))
        for f in files:
            with Image.open(os.path.join(d, f)) as im:
                im = im.convert("RGB")
                if im.size != (32, 32):
                    im = im.resize((32, 32), Image.BICUBIC)
                xs.append(np.asarray(im, dtype=np.uint8))
            ys.append(label)
            paths.append(f"{split}/{name}/{f}")
        print(f"  {split}/{name}: {len(files)} images")
    return np.stack(xs), np.array(ys, dtype=np.int64), np.array(paths)


def hashes(x):
    return np.array([hashlib.md5(im.tobytes()).hexdigest() for im in x])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("data", "cifake"))
    ap.add_argument("--out", default=os.path.join("data", "cache", "cifake.npz"))
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("Loading images ...")
    x_tr, y_tr, p_tr = load_split(args.root, "train")
    x_te, y_te, p_te = load_split(args.root, "test")

    h_tr, h_te = hashes(x_tr), hashes(x_te)
    test_set = set(h_te)
    leak = np.array([h in test_set for h in h_tr])
    n_dup_test = int(len(h_te) - len(set(h_te)))
    print(f"Train images identical to a test image (dropped): {leak.sum()}")
    x_tr, y_tr, p_tr, h_tr = x_tr[~leak], y_tr[~leak], p_tr[~leak], h_tr[~leak]

    # Same pixels with conflicting labels would be unlearnable noise; report them.
    label_by_hash = {}
    conflicts = 0
    for h, y in zip(h_tr, y_tr):
        if h in label_by_hash and label_by_hash[h] != y:
            conflicts += 1
        label_by_hash.setdefault(h, y)

    # Group-aware stratified split: identical images share one group -> one split.
    rng = np.random.default_rng(args.seed)
    uniq, inverse = np.unique(h_tr, return_inverse=True)
    group_label = np.zeros(len(uniq), dtype=np.int64)
    group_label[inverse] = y_tr
    val_groups = []
    for c in range(len(CLASS_NAMES)):
        g = np.where(group_label == c)[0]
        rng.shuffle(g)
        val_groups.append(g[: int(round(args.val_frac * len(g)))])
    is_val_group = np.zeros(len(uniq), dtype=bool)
    is_val_group[np.concatenate(val_groups)] = True
    is_val = is_val_group[inverse]

    out = {
        "x_train": x_tr[~is_val], "y_train": y_tr[~is_val], "p_train": p_tr[~is_val],
        "x_val": x_tr[is_val], "y_val": y_tr[is_val], "p_val": p_tr[is_val],
        "x_test": x_te, "y_test": y_te, "p_test": p_te,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **out)

    summary = {
        "seed": args.seed,
        "val_frac": args.val_frac,
        "train_images_dropped_as_identical_to_test": int(leak.sum()),
        "duplicate_images_within_train_groups": int(len(h_tr) - len(uniq)),
        "identical_images_with_conflicting_labels_in_train": conflicts,
        "duplicate_images_within_test": n_dup_test,
        "counts": {
            split: {name: int((out[f"y_{split}"] == i).sum()) for i, name in enumerate(CLASS_NAMES)}
            for split in ("train", "val", "test")
        },
        "pixel_mean_rgb": {
            name: [float(v) for v in x_tr[y_tr == i].reshape(-1, 3).mean(0) / 255.0]
            for i, name in enumerate(CLASS_NAMES)
        },
    }
    save_json(summary, os.path.join(os.path.dirname(args.out), "data_summary.json"))
    for split in ("train", "val", "test"):
        with open(os.path.join(os.path.dirname(args.out), f"{split}_files.txt"), "w") as f:
            f.write("\n".join(out[f"p_{split}"].tolist()))
    print("Summary:", summary["counts"])
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
