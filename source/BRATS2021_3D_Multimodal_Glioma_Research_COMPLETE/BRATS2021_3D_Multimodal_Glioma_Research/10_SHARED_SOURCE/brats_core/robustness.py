"""Inference-time stress tests (TN3.3, 'inference stress test' -- NOT a solution to missing modalities) on z-scored inputs (C,X,Y,Z)."""
import numpy as np
from scipy import ndimage as ndi

STRESS = {
    "noise_0.1": ("gaussian_noise", {"sigma": 0.1}), "noise_0.2": ("gaussian_noise", {"sigma": 0.2}),
    "blur_1": ("gaussian_blur", {"sigma_vox": 1.0}), "blur_2": ("gaussian_blur", {"sigma_vox": 2.0}),
    "bias_mild": ("bias_field", {"strength": 0.3}), "bias_strong": ("bias_field", {"strength": 0.7}),
    "missing_t1": ("missing_modality", {"idx": [0]}), "missing_t1ce": ("missing_modality", {"idx": [1]}),
    "missing_t2": ("missing_modality", {"idx": [2]}), "missing_flair": ("missing_modality", {"idx": [3]}),
}


def gaussian_noise(img, fg, sigma, seed=0):
    rng = np.random.default_rng(seed); out = img + rng.normal(0, sigma, img.shape).astype(img.dtype)
    return out * (fg > 0)                       # background stays 0 like the preprocessed data


def gaussian_blur(img, fg, sigma_vox, seed=0):
    return np.stack([ndi.gaussian_filter(c, sigma_vox) for c in img]).astype(img.dtype) * (fg > 0)


def bias_field(img, fg, strength, seed=0, grid=4):
    """Smooth multiplicative field exp(strength * s(x)), s smooth random in [-1,1] (low-frequency, per modality)."""
    rng = np.random.default_rng(seed); out = np.empty_like(img)
    for i, c in enumerate(img):
        coarse = rng.uniform(-1, 1, (grid, grid, grid))
        field = ndi.zoom(coarse, [s / grid for s in c.shape], order=3)[: c.shape[0], : c.shape[1], : c.shape[2]]
        out[i] = c * np.exp(strength * field)
    return out * (fg > 0)


def missing_modality(img, fg, idx, seed=0):
    out = img.copy(); out[list(idx)] = 0.0       # zeroing AFTER normalisation (same convention as M-configs)
    return out


def apply_stress(name, img, fg, seed=0):
    fn, kw = STRESS[name]
    return globals()[fn](img, fg, seed=seed, **kw)
