"""Computational cost: params, FLOPs (torch FlopCounterMode, per patch), peak VRAM, latency with warm-up (median/IQR)."""
import time
import numpy as np
import torch


def count_flops(model, patch, in_ch=4, device="cpu"):
    """FLOPs (multiply-adds x2, as counted by torch.utils.flop_counter) for ONE forward on one patch. Total = per-patch x number of patches."""
    from torch.utils.flop_counter import FlopCounterMode
    orig = next(model.parameters()).device; was_training = model.training
    model.eval().to(device); x = torch.zeros(1, in_ch, *patch, device=device)
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
    finally:
        model.to(orig).train(was_training)          # never leave the caller's model on another device
    return int(fc.get_total_flops())


def n_patches_sliding(shape, patch, overlap=0.5):
    from .inference import _starts
    steps = [max(int(round(p * (1 - overlap))), 1) for p in patch]
    n = 1
    for s, p, st in zip(shape, patch, steps):
        n *= len(_starts(max(s, p), p, st))
    return n


def time_fn(fn, n=20, warmup=5, sync=True):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        if sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter(); fn()
        if sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    a = np.asarray(ts)
    return {"median_s": float(np.median(a)), "q25_s": float(np.quantile(a, .25)), "q75_s": float(np.quantile(a, .75)), "mean_s": float(a.mean()), "sd_s": float(a.std(ddof=1)) if n > 1 else 0.0, "n": n}


def peak_vram_gb(fn, device="cuda"):
    if not torch.cuda.is_available():
        return None
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device); fn(); torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated(device) / 1024**3
