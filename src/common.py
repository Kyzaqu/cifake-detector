"""Shared helpers: seeding, device selection, data cache loading, datasets."""
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from perturb import random_perturbation

# Label convention used everywhere: REAL = 0, FAKE (AI-generated) = 1 (positive class).
CLASS_NAMES = ["REAL", "FAKE"]
DEFAULT_CACHE = os.path.join("data", "cache", "cifake.npz")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_cache(path: str = DEFAULT_CACHE) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python src/prepare_data.py` first (see README)."
        )
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def to_tensor_batch(x_uint8: np.ndarray) -> torch.Tensor:
    """(N,32,32,3) uint8 -> (N,3,32,32) float in [0,1]."""
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255.0)


class CifakeTrainDataset(Dataset):
    """Training dataset with on-the-fly augmentation.

    aug="basic":  random crop (pad 4, reflect) + horizontal flip.
    aug="robust": basic + with prob. 0.5 one random JPEG / blur / noise corruption.
    aug="none":   no augmentation.
    Augmentations are generated on the fly, so augmented copies never cross splits.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, aug: str = "basic"):
        self.x, self.y, self.aug = x, y, aug

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i]
        if self.aug in ("basic", "robust"):
            padded = np.pad(img, ((4, 4), (4, 4), (0, 0)), mode="reflect")
            r, c = np.random.randint(0, 9, size=2)
            img = padded[r:r + 32, c:c + 32]
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
        if self.aug == "robust" and np.random.rand() < 0.5:
            img = random_perturbation(np.ascontiguousarray(img), np.random)
        t = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float().div_(255.0)
        return t, torch.tensor(self.y[i], dtype=torch.float32)


class ArrayDataset(Dataset):
    """Evaluation dataset: no augmentation."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = to_tensor_batch(x)
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
