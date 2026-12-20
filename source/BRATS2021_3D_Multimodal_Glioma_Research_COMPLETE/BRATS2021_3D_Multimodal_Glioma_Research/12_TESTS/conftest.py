import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_SHARED_SOURCE"))


def synthetic_manifest(n=1251, seed=0):
    rng = np.random.default_rng(seed)
    has_et = (rng.random(n) > 0.0264).astype(int)
    vox_wt = rng.integers(3000, 250000, n)
    vox_et = np.where(has_et == 1, rng.integers(100, 60000, n), 0)
    return pd.DataFrame({"case_id": [f"BraTS2021_{i:05d}" for i in range(n)], "has_et": has_et, "vox_et": vox_et, "vox_wt": vox_wt})


def synthetic_volume(shape=(48, 52, 44), seed=0):
    """Fake 'preprocessed' case: z-scored image + nested tumour labels. SYNTHETIC - used only by unit tests."""
    rng = np.random.default_rng(seed)
    X, Y, Z = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = np.array(shape) / 2 + rng.integers(-4, 5, 3)
    r = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2)
    seg = np.zeros(shape, np.uint8); seg[r < 10] = 2; seg[r < 7] = 1; seg[r < 4] = 3
    fg = (((X - shape[0] / 2) / (shape[0] / 2)) ** 2 + ((Y - shape[1] / 2) / (shape[1] / 2)) ** 2 + ((Z - shape[2] / 2) / (shape[2] / 2)) ** 2 < 1).astype(np.uint8)
    img = rng.normal(0, 1, (4,) + shape).astype(np.float32) * fg
    img[1] += (seg == 3) * 2.0; img[3] += (seg > 0) * 1.5
    return img, seg, fg


@pytest.fixture
def synth_case():
    return synthetic_volume()
