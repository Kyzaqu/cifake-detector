"""Image modifications used to test robustness (JPEG compression, Gaussian blur, Gaussian noise).

All functions take and return uint8 arrays of shape (H, W, 3) or (N, H, W, 3).
Test-time perturbations are deterministic (fixed seed for noise), so every model is
evaluated on exactly the same modified images.
"""
import io

import numpy as np
from PIL import Image, ImageFilter

# name -> (family, level). Levels go from mild to severe.
CONDITIONS = {
    "clean": ("clean", None),
    "jpeg_q90": ("jpeg", 90),
    "jpeg_q70": ("jpeg", 70),
    "jpeg_q50": ("jpeg", 50),
    "jpeg_q30": ("jpeg", 30),
    "jpeg_q10": ("jpeg", 10),
    "blur_s0.5": ("blur", 0.5),
    "blur_s1.0": ("blur", 1.0),
    "blur_s1.5": ("blur", 1.5),
    "noise_0.02": ("noise", 0.02),
    "noise_0.05": ("noise", 0.05),
    "noise_0.10": ("noise", 0.10),
}


def jpeg_one(img: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def blur_one(img: np.ndarray, sigma: float) -> np.ndarray:
    # PIL's GaussianBlur radius is the standard deviation of the Gaussian kernel.
    return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=float(sigma))), dtype=np.uint8)


def noise_one(img: np.ndarray, std: float, rng) -> np.ndarray:
    x = img.astype(np.float32) / 255.0 + rng.normal(0.0, std, size=img.shape).astype(np.float32)
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def apply_condition(x: np.ndarray, name: str, seed: int = 1234) -> np.ndarray:
    """Apply a named condition to a batch (N, H, W, 3) uint8."""
    family, level = CONDITIONS[name]
    if family == "clean":
        return x.copy()
    if family == "jpeg":
        return np.stack([jpeg_one(im, level) for im in x])
    if family == "blur":
        return np.stack([blur_one(im, level) for im in x])
    if family == "noise":
        rng = np.random.default_rng(seed)
        return np.stack([noise_one(im, level, rng) for im in x])
    raise ValueError(name)


def random_perturbation(img: np.ndarray, rng) -> np.ndarray:
    """Random corruption used only by the optional 'robust' training augmentation.
    Ranges deliberately overlap but are not identical to the test levels."""
    k = rng.randint(0, 3)
    if k == 0:
        return jpeg_one(img, rng.randint(30, 96))
    if k == 1:
        return blur_one(img, rng.uniform(0.2, 1.2))
    return noise_one(img, rng.uniform(0.0, 0.06), np.random.default_rng(rng.randint(0, 2**31 - 1)))
