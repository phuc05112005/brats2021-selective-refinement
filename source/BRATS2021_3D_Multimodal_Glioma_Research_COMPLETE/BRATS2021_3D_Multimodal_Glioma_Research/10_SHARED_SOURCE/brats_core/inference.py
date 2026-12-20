"""Sliding-window inference with Gaussian blending (own implementation, overlap 0.5 by default) and flip-TTA."""
import itertools
import numpy as np
import torch
import torch.nn.functional as F


def gaussian_importance(patch, sigma_scale=0.125):
    ax = []
    for p in patch:
        x = np.arange(p) - (p - 1) / 2.0
        ax.append(np.exp(-0.5 * (x / (sigma_scale * p)) ** 2))
    g = ax[0][:, None, None] * ax[1][None, :, None] * ax[2][None, None, :]
    g = g / g.max()
    return np.clip(g, 1e-3, None).astype(np.float32)


def _starts(n, p, step):
    if n <= p:
        return [0]
    s = list(range(0, n - p + 1, step))
    if s[-1] != n - p:
        s.append(n - p)
    return s


@torch.no_grad()
def sliding_window_probs(forward_fn, image, patch, overlap=0.5, device="cpu", amp=False, batch_size=1, sigma_scale=0.125, return_logits=False):
    """forward_fn(x[B,C,p,p,p]) -> logits[B,4,p,p,p].  image: float tensor/ndarray (C,X,Y,Z).
    Returns softmax probabilities (4,X,Y,Z) float32 (CPU tensor); with return_logits=True the Gaussian-blended LOGITS instead."""
    img = torch.as_tensor(image, dtype=torch.float32)
    C, X, Y, Z = img.shape
    pad = [max(p - n, 0) for p, n in zip(patch, (X, Y, Z))]
    if any(pad):
        img = F.pad(img, (0, pad[2], 0, pad[1], 0, pad[0]))
    Xp, Yp, Zp = img.shape[1:]
    steps = [max(int(round(p * (1 - overlap))), 1) for p in patch]
    coords = list(itertools.product(_starts(Xp, patch[0], steps[0]), _starts(Yp, patch[1], steps[1]), _starts(Zp, patch[2], steps[2])))
    w = torch.from_numpy(gaussian_importance(patch, sigma_scale))
    acc = None; wsum = torch.zeros((Xp, Yp, Zp), dtype=torch.float32)
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        x = torch.stack([img[:, a:a + patch[0], b:b + patch[1], c:c + patch[2]] for a, b, c in chunk]).to(device)
        with torch.autocast(device_type="cuda", enabled=bool(amp and str(device).startswith("cuda"))):
            logits = forward_fn(x)
        probs = (logits.float() if return_logits else F.softmax(logits.float(), dim=1)).cpu()
        if acc is None:
            acc = torch.zeros((probs.shape[1], Xp, Yp, Zp), dtype=torch.float32)
        for (a, b, c), p in zip(chunk, probs):
            acc[:, a:a + patch[0], b:b + patch[1], c:c + patch[2]] += p * w
            wsum[a:a + patch[0], b:b + patch[1], c:c + patch[2]] += w
    out = acc / wsum.clamp(min=1e-6)
    return out[:, :X, :Y, :Z].contiguous()


def all_flips():
    """8 fixed flip combinations (identity included) over the 3 spatial axes."""
    return [tuple(a for a, f in zip((0, 1, 2), combo) if f) for combo in itertools.product([0, 1], repeat=3)]


@torch.no_grad()
def tta_flip_probs(forward_fn, image, patch, flips=None, **kw):
    """Average of probabilities over flip-TTA (flip image -> predict -> flip probabilities back).
    Returns (mean_probs (4,X,Y,Z), variance_map (X,Y,Z) = mean over classes of variance across TTA passes)."""
    flips = flips or all_flips()
    img = torch.as_tensor(image, dtype=torch.float32)
    runs = []
    for fl in flips:
        dims = tuple(a + 1 for a in fl)
        x = torch.flip(img, dims) if dims else img
        p = sliding_window_probs(forward_fn, x, patch, **kw)
        runs.append(torch.flip(p, dims) if dims else p)
    st = torch.stack(runs)
    return st.mean(0), st.var(0, unbiased=False).mean(0)
