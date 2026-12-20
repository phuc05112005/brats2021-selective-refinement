"""Explainability helpers for segmentation networks (TN5). Targets are scalar functions of the logits (e.g. summed ET probability in a ROI)."""
import numpy as np
import torch
import torch.nn.functional as F
from .constants import REGIONS


def region_score(logits, region="ET", roi=None):
    p = F.softmax(logits.float(), 1)
    ch = {"ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}[region]
    s = p[:, ch].sum(1)
    return (s * roi).sum() if roi is not None else s.sum()


def _ig_alphas(steps):
    """Trapezoid nodes on [0,1], dense near 0: InstanceNorm networks are almost scale-invariant, so f(alpha*x) changes abruptly at tiny alpha
    when the baseline is all-zero; a uniform grid misses that jump and breaks completeness."""
    n1 = max(steps // 2, 2)
    a = np.unique(np.concatenate([[0.0], np.geomspace(1e-5, 1e-1, n1), np.linspace(1e-1, 1.0, steps - n1 + 1)]))
    w = np.zeros_like(a); d = np.diff(a); w[:-1] += d / 2; w[1:] += d / 2
    return a, w


def integrated_gradients(model, x, region="ET", roi=None, steps=32, baseline=None, forward=None):
    """IG w.r.t. the input channels. x (1,C,D,H,W). Returns attribution and the completeness gap |sum(attr)-(f(x)-f(b))|/|f(x)-f(b)| (report it)."""
    fwd = forward or (lambda m, z: (lambda o: o["final"] if isinstance(o, dict) else o)(m(z)))
    b = torch.zeros_like(x) if baseline is None else baseline
    model.eval(); total = torch.zeros_like(x)
    alphas, weights = _ig_alphas(steps)
    for al, w in zip(alphas, weights):
        z = (b + float(al) * (x - b)).clone().requires_grad_(True)
        g, = torch.autograd.grad(region_score(fwd(model, z), region, roi), z); total += float(w) * g
    attr = (x - b) * total
    with torch.no_grad():
        d = (region_score(fwd(model, x), region, roi) - region_score(fwd(model, b), region, roi)).item()
    gap = abs(attr.sum().item() - d) / max(abs(d), 1e-8)
    return attr.detach(), gap


def gradcam3d(model, x, target_layer, region="ET", roi=None, forward=None):
    """3D Grad-CAM on `target_layer` (a module). Returns CAM upsampled to the input size, normalised to [0,1]."""
    fwd = forward or (lambda m, z: (lambda o: o["final"] if isinstance(o, dict) else o)(m(z)))
    store = {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    model.eval(); x = x.clone().requires_grad_(False)
    out = fwd(model, x); h1.remove()
    score = region_score(out, region, roi)
    g, = torch.autograd.grad(score, store["a"])
    w = g.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((w * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)
    cam = cam - cam.min(); cam = cam / cam.max().clamp_min(1e-8)
    return cam.detach()


@torch.no_grad()
def occlusion_sensitivity(model, x, region="ET", roi=None, block=16, stride=16, forward=None, fill=0.0):
    """Occlude cubic blocks (all modalities) and record the drop of the region score. Returns (map at block resolution, baseline score)."""
    fwd = forward or (lambda m, z: (lambda o: o["final"] if isinstance(o, dict) else o)(m(z)))
    model.eval(); base = region_score(fwd(model, x), region, roi).item()
    D, H, W = x.shape[2:]
    xs, ys, zs = list(range(0, D - block + 1, stride)), list(range(0, H - block + 1, stride)), list(range(0, W - block + 1, stride))
    out = np.zeros((len(xs), len(ys), len(zs)), np.float32)
    for i, a in enumerate(xs):
        for j, b in enumerate(ys):
            for k, c in enumerate(zs):
                z = x.clone(); z[:, :, a:a + block, b:b + block, c:c + block] = fill
                out[i, j, k] = base - region_score(fwd(model, z), region, roi).item()
    return out, base
