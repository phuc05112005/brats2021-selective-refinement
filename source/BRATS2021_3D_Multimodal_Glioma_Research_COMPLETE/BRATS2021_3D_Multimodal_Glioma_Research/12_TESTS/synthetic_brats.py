"""SYNTHETIC BraTS-like TAR generator for integration/smoke tests ONLY (never research data). Mimics the naming of BraTS2021_Training_Data.tar."""
import gzip, io, tarfile
from pathlib import Path
import numpy as np

COMPS = ["t1", "t1ce", "t2", "flair", "seg"]


def make_case_arrays(seed, shape=(36, 36, 30)):
    rng = np.random.default_rng(seed)
    X, Y, Z = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = np.array(shape) / 2 + rng.integers(-3, 4, 3)
    r = np.sqrt(((X - c[0]) / 1.0) ** 2 + ((Y - c[1]) / 1.0) ** 2 + ((Z - c[2]) / 1.0) ** 2)
    R = rng.uniform(4, 9)
    seg = np.zeros(shape, np.uint8); seg[r < R] = 2; seg[r < 0.65 * R] = 1
    if rng.random() > 0.03:
        seg[r < 0.35 * R] = 4
    brain = (((X - shape[0] / 2) / (shape[0] / 2.3)) ** 2 + ((Y - shape[1] / 2) / (shape[1] / 2.3)) ** 2 + ((Z - shape[2] / 2) / (shape[2] / 2.3)) ** 2) < 1
    mods = {}
    for i, m in enumerate(COMPS[:4]):
        base = (rng.integers(80, 120) + 4 * rng.integers(0, 8, shape)).astype(np.int16)
        base = base + (seg > 0) * (30 + 10 * i) + (seg == 4) * 40 * (m == "t1ce")
        mods[m] = (base * brain).astype(np.int16)
    mods["seg"] = (seg * brain).astype(np.uint8)
    return mods


def write_tar(path, patient_ids, shape=(36, 36, 30), lps=True):
    import nibabel as nib
    aff = np.diag([-1.0, -1.0, 1.0, 1.0]) if lps else np.eye(4)
    with tarfile.open(path, "w") as t:
        for k, pid in enumerate(patient_ids):
            arrs = make_case_arrays(k, shape)
            for comp in COMPS:
                raw = nib.Nifti1Image(arrs[comp], aff).to_bytes(); data = gzip.compress(raw, 3, mtime=0)
                ti = tarfile.TarInfo(f"BraTS2021_Training_Data/{pid}/{pid}_{comp}.nii.gz"); ti.size = len(data); t.addfile(ti, io.BytesIO(data))
        ti = tarfile.TarInfo("BraTS2021_Training_Data/.DS_Store"); ti.size = 4; t.addfile(ti, io.BytesIO(b"junk"))
