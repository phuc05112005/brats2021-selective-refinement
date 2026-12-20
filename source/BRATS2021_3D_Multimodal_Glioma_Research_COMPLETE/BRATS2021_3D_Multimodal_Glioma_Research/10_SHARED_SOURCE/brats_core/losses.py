"""Training losses: CE + Dice over ET/TC/WT (from summed class probabilities) and Kervadec-style signed-distance boundary loss (R1)."""
import numpy as np
import torch
import torch.nn.functional as F
from .constants import REGIONS


def region_targets(target):
    """target (B,D,H,W) long -> (B,3,D,H,W) float [ET,TC,WT]."""
    return torch.stack([torch.isin(target, torch.tensor(v, device=target.device)).float() for v in REGIONS.values()], dim=1)


def region_probs_t(probs):
    p1, p2, p3 = probs[:, 1], probs[:, 2], probs[:, 3]
    return torch.stack([p3, p1 + p3, p1 + p2 + p3], dim=1)


def soft_dice_regions(logits, target, eps=1e-5):
    probs = F.softmax(logits.float(), dim=1)
    p, g = region_probs_t(probs), region_targets(target)
    dims = (0, 2, 3, 4)
    inter = (p * g).sum(dims); den = p.sum(dims) + g.sum(dims)
    dice = (2 * inter + eps) / (den + eps)            # empty GT & empty pred -> ~1
    return 1.0 - dice.mean()


class CEDiceLoss(torch.nn.Module):
    def __init__(self, w_ce=1.0, w_dice=1.0):
        super().__init__(); self.w_ce, self.w_dice = w_ce, w_dice

    def forward(self, logits, target):
        return self.w_ce * F.cross_entropy(logits.float(), target) + self.w_dice * soft_dice_regions(logits, target)


def signed_distance(mask):
    """mask: bool ndarray 3D -> signed distance (positive outside, negative inside), normalised by max |d|.
    Empty or full masks return zeros (region excluded from the boundary term, as the design requires)."""
    from scipy.ndimage import distance_transform_edt as edt
    if not mask.any() or mask.all():
        return np.zeros(mask.shape, dtype=np.float32)
    d = edt(~mask) - edt(mask)
    d = d / max(float(np.abs(d).max()), 1e-6)
    return d.astype(np.float32)


def boundary_loss(logits, target):
    """Mean over regions/batch of  sum(prob_region * SDM_region)/N  (Kervadec 2021). SDMs computed on CPU from the *training* target."""
    probs = region_probs_t(F.softmax(logits.float(), dim=1))
    g = region_targets(target).cpu().numpy() > 0.5
    sdm = np.zeros(g.shape, dtype=np.float32)
    for b in range(g.shape[0]):
        for r in range(g.shape[1]):
            sdm[b, r] = signed_distance(g[b, r])
    sdm_t = torch.from_numpy(sdm).to(probs.device)
    valid = torch.tensor([[float(np.abs(sdm[b, r]).sum() > 0) for r in range(g.shape[1])] for b in range(g.shape[0])], device=probs.device)
    per = (probs * sdm_t).mean(dim=(2, 3, 4))           # (B,3)
    n = valid.sum().clamp(min=1.0)
    return (per * valid).sum() / n


class CEDiceBoundaryLoss(torch.nn.Module):
    """R1:  CE + Dice + lambda * boundary,  lambda in {0.01,0.05,0.1} (design)."""
    def __init__(self, lam=0.05):
        super().__init__(); self.base, self.lam = CEDiceLoss(), lam

    def forward(self, logits, target):
        return self.base(logits, target) + self.lam * boundary_loss(logits, target)
