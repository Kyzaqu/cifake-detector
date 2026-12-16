"""Write a tiny stand-in dataset with the CIFAKE folder layout, for testing the pipeline only.
REAL = smooth random blobs, FAKE = the same plus a faint periodic texture. NOT real data."""
import os, sys
import numpy as np
from PIL import Image

root = sys.argv[1] if len(sys.argv) > 1 else "smoke/cifake"
rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:32, 0:32]
for split, n in (("train", 600), ("test", 150)):
    for cls in ("REAL", "FAKE"):
        d = os.path.join(root, split, cls); os.makedirs(d, exist_ok=True)
        for i in range(n):
            base = rng.uniform(0, 255, size=(4, 4, 3)).astype(np.uint8)
            img = np.asarray(Image.fromarray(base).resize((32, 32), Image.BICUBIC), dtype=np.float32)
            if cls == "FAKE":
                img += 12 * np.sin(xx * 1.6 + rng.uniform(0, 6))[..., None]
            img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(os.path.join(d, f"{i}.jpg"), quality=95)
print("dummy data written to", root)
