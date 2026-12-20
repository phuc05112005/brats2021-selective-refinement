import numpy as np
from .constants import LABEL_TO_CONTIGUOUS, CONTIGUOUS_TO_LABEL, REGIONS

_LUT_FWD = np.full(256, 255, dtype=np.uint8)
for _k, _v in LABEL_TO_CONTIGUOUS.items():
    _LUT_FWD[_k] = _v
_LUT_INV = np.full(256, 255, dtype=np.uint8)
for _k, _v in CONTIGUOUS_TO_LABEL.items():
    _LUT_INV[_k] = _v


def native_to_contiguous(seg):
    seg = np.asarray(seg)
    r = np.rint(seg).astype(np.int64)
    if r.min() < 0 or r.max() > 255:
        raise ValueError("labels outside 0..255")
    out = _LUT_FWD[r]
    if (out == 255).any():
        bad = sorted(set(np.unique(r[out == 255]).tolist()))
        raise ValueError(f"unexpected native labels: {bad}")
    return out


def contiguous_to_native(seg):
    seg = np.asarray(seg).astype(np.int64)
    if seg.min() < 0 or seg.max() > 3:
        raise ValueError("contiguous labels must be in 0..3")
    return _LUT_INV[seg]


def region_masks(seg):
    """seg in contiguous labels -> dict of boolean masks ET/TC/WT."""
    seg = np.asarray(seg)
    return {k: np.isin(seg, v) for k, v in REGIONS.items()}


def region_probs(probs, class_dim=1):
    """probs: softmax output with class axis `class_dim` (torch or numpy). Returns stack [ET,TC,WT] on the same axis."""
    import numpy as _np
    take = (lambda i: probs.select(class_dim, i)) if hasattr(probs, "select") else (lambda i: _np.take(probs, i, axis=class_dim))
    p1, p2, p3 = take(1), take(2), take(3)
    et, tc, wt = p3, p1 + p3, p1 + p2 + p3
    if hasattr(probs, "select"):
        import torch
        return torch.stack([et, tc, wt], dim=class_dim)
    return _np.stack([et, tc, wt], axis=class_dim)
