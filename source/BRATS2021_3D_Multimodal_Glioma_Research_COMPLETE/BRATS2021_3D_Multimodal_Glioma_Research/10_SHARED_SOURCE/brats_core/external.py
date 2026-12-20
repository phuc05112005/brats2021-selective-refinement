"""External-validation manifest + label-scheme compatibility checks (no training, no threshold tuning on external labels)."""
import re
from pathlib import Path
import numpy as np
import pandas as pd

# file suffix patterns (case-insensitive regex on the file name) -> component. Adjust after inspecting the real dataset layout.
SCHEMES = {
    "brats2023_like": {"t1": r"[-_]t1n\.nii", "t1ce": r"[-_]t1c\.nii", "t2": r"[-_]t2w\.nii", "flair": r"[-_]t2f\.nii", "seg": r"[-_]seg\.nii"},
    "ucsf_pdgm_like": {"t1": r"_T1\.nii", "t1ce": r"_T1c\.nii", "t2": r"_T2\.nii", "flair": r"_FLAIR\.nii", "seg": r"_tumor_segmentation\.nii"},
}
# native label sets: which integer labels mean NCR/NET, ED, ET. BraTS2021 -> {1,2,4}; BraTS2023+ and UCSF-PDGM are published with {1,2,3}(ET=3) -- verify!
LABEL_SCHEMES = {"brats2021": {1: 1, 2: 2, 4: 3}, "et_is_3": {1: 1, 2: 2, 3: 3}}


def build_external_manifest(root, scheme):
    pats = SCHEMES[scheme]; root = Path(root); rows = []
    for d in sorted({p.parent for p in root.rglob("*.nii*")}):
        files = [p for p in d.iterdir() if p.is_file() and ".nii" in p.name]
        row = {"case_id": d.name, "dir": str(d)}
        for comp, pat in pats.items():
            hit = [f for f in files if re.search(pat, f.name, re.I)]
            row[comp] = str(hit[0]) if len(hit) == 1 else None
            row[f"{comp}_n"] = len(hit)
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["complete"] = df[list(pats)].notna().all(axis=1)
    return df


def map_external_labels(seg, scheme):
    """seg native int array -> contiguous 0..3. Raises if unexpected labels (never guesses a mapping)."""
    m = LABEL_SCHEMES[scheme]; out = np.zeros(seg.shape, np.uint8); seen = set(np.unique(seg).astype(int).tolist()) - {0}
    if not seen <= set(m):
        raise ValueError(f"labels {sorted(seen - set(m))} not covered by scheme '{scheme}'")
    for k, v in m.items():
        out[seg == k] = v
    return out


def exclude_overlap_with_brats(ext_manifest, ext_hashes, brats_hashes):
    """Drop external cases whose T1ce decompressed-content hash matches any BraTS2021 case. Returns (kept manifest, overlap list)."""
    bset = set(brats_hashes)
    dup = [c for c, h in ext_hashes.items() if h in bset]
    return ext_manifest[~ext_manifest.case_id.isin(dup)].copy(), dup
