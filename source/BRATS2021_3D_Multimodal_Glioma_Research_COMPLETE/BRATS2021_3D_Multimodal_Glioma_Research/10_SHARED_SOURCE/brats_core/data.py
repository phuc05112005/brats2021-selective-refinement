"""E1-NPZ loading, tumor-centred / brain-random patch sampling, light augmentation, leakage-guarded Dataset."""
import math
from pathlib import Path
import numpy as np
from .constants import REGIONS, P_TUMOR_CENTERED
from .splits import assert_ids_in_split


def load_case(npz_path):
    """-> image float32 (C,X,Y,Z), seg uint8 (X,Y,Z), fg uint8 (X,Y,Z). Accepts float16 or float32 storage."""
    with np.load(npz_path) as d:
        missing = {"image", "seg", "foreground"} - set(d.files)
        if missing:
            raise KeyError(f"{npz_path}: missing keys {sorted(missing)} (found {d.files})")
        return d["image"].astype(np.float32, copy=False), d["seg"], d["foreground"]


def choose_center(seg, fg, rng, p_tumor=P_TUMOR_CENTERED):
    """50% (p_tumor) centre on a random tumour voxel (seg>0), else a random brain voxel (fg>0)."""
    use_tumor = rng.random() < p_tumor and (seg > 0).any()
    mask = (seg > 0) if use_tumor else (fg > 0)
    flat = np.flatnonzero(mask)                         # same C-order as argwhere -> identical samples, but 3x less memory/time
    if len(flat) == 0:
        flat = np.arange(mask.size)
    c = np.array(np.unravel_index(flat[rng.integers(len(flat))], mask.shape))
    return c, use_tumor


def _window(center, patch, shape):
    start = [int(c) - p // 2 for c, p in zip(center, patch)]
    # shift so the window lies inside the volume when possible (prefer not padding)
    for a in range(3):
        if shape[a] >= patch[a]:
            start[a] = min(max(start[a], 0), shape[a] - patch[a])
    return start


def extract_patch(arr, start, patch, fill=0):
    """arr (...,X,Y,Z); returns (...,px,py,pz) zero padded if window leaves the volume. Also returns valid-region mask."""
    lead = arr.shape[:-3]
    out = np.full(lead + tuple(patch), fill, dtype=arr.dtype)
    src, dst = [], []
    for a in range(3):
        s, p, n = start[a], patch[a], arr.shape[-3 + a]
        lo, hi = max(s, 0), min(s + p, n)
        src.append(slice(lo, hi)); dst.append(slice(lo - s, hi - s))
    out[(Ellipsis,) + tuple(dst)] = arr[(Ellipsis,) + tuple(src)]
    return out


def _region_counts(seg):
    c = np.bincount(np.asarray(seg).ravel(), minlength=4)[:4]
    return {"ET": int(c[3]), "TC": int(c[1] + c[3]), "WT": int(c[1] + c[2] + c[3])}


def patch_retention(seg, start, patch, totals=None):
    """Fraction of ET/TC/WT voxels of the whole volume that fall inside the patch window.
    `totals` (output of _region_counts(seg)) can be passed to avoid recounting the full volume for every patch."""
    tot = totals or _region_counts(seg)
    inside = _region_counts(extract_patch(seg, start, patch))
    return {k: (inside[k] / tot[k]) if tot[k] > 0 else float("nan") for k in REGIONS}


def sample_patch(image, seg, fg, patch, rng, p_tumor=P_TUMOR_CENTERED):
    center, used_tumor = choose_center(seg, fg, rng, p_tumor)
    start = _window(center, patch, seg.shape)
    return extract_patch(image, start, patch), extract_patch(seg, start, patch), start, used_tumor


def random_affine_torch(image, seg, rng, max_rot_deg=10.0, scale=(0.95, 1.05)):
    """Light affine on a patch (torch tensors C,D,H,W / D,H,W). Trilinear for image, nearest for labels."""
    import torch
    import torch.nn.functional as F
    ang = [math.radians(rng.uniform(-max_rot_deg, max_rot_deg)) for _ in range(3)]
    s = rng.uniform(*scale)
    cx, sx, cy, sy, cz, sz = math.cos(ang[0]), math.sin(ang[0]), math.cos(ang[1]), math.sin(ang[1]), math.cos(ang[2]), math.sin(ang[2])
    Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
    Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
    Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
    A = (Rz @ Ry @ Rx) / s
    theta = torch.cat([A, torch.zeros(3, 1)], dim=1).unsqueeze(0)
    grid = F.affine_grid(theta, (1, 1) + tuple(seg.shape), align_corners=False)
    img = F.grid_sample(image.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    lab = F.grid_sample(seg[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0].long()
    return img, lab


def augment(image, seg, rng, p_flip=0.5, p_intensity=0.5, p_affine=0.2):
    import torch
    for ax in (1, 2, 3):
        if rng.random() < p_flip:
            image = torch.flip(image, dims=(ax,)); seg = torch.flip(seg, dims=(ax - 1,))
    if rng.random() < p_intensity:
        scale = torch.tensor(rng.uniform(0.9, 1.1, size=(image.shape[0], 1, 1, 1)), dtype=image.dtype)
        shift = torch.tensor(rng.uniform(-0.1, 0.1, size=(image.shape[0], 1, 1, 1)), dtype=image.dtype)
        image = image * scale + shift
    if rng.random() < p_affine:
        image, seg = random_affine_torch(image, seg, rng)
    return image, seg


class PatchDataset:
    """torch-style Dataset (duck-typed so that this module imports without torch).  Sample i is a deterministic function of
    (seed, epoch_offset, i): reproducible and resumable.  Training ids MUST belong to the allowed splits (default: train)."""
    def __init__(self, case_ids, npz_dir, patch, split_df, seed=0, n_samples=1000, allowed=("train",),
                 augment_on=True, p_tumor=P_TUMOR_CENTERED, offset=0, zero_channels=()):
        assert_ids_in_split(case_ids, split_df, allowed)      # <- leakage guard
        self.ids = list(case_ids); self.dir = Path(npz_dir); self.patch = tuple(patch)
        self.seed, self.n, self.augment_on, self.p_tumor, self.offset = seed, n_samples, augment_on, p_tumor, offset
        self.zero_channels = tuple(zero_channels)      # modality ablation: channels zeroed AFTER normalisation (train+eval)
        missing = [i for i in self.ids if not (self.dir / f"{i}.npz").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} NPZ missing, e.g. {missing[:3]} in {self.dir}")

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import torch
        rng = np.random.default_rng([self.seed, self.offset + int(i)])
        cid = self.ids[int(rng.integers(len(self.ids)))]
        image, seg, fg = load_case(self.dir / f"{cid}.npz")
        if self.zero_channels:
            image[list(self.zero_channels)] = 0.0
        pi, ps, start, used_tumor = sample_patch(image, seg, fg, self.patch, rng, self.p_tumor)
        pi, ps = torch.from_numpy(pi), torch.from_numpy(ps.astype(np.int64))
        if self.augment_on:
            pi, ps = augment(pi, ps, rng)
        return {"image": pi, "seg": ps, "case_id": cid, "tumor_centered": bool(used_tumor)}
