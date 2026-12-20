"""Uncertainty estimators U1-U6. Everything except the *oracle* functions uses only inference-time information."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .components import ComponentUnavailable


def margin_uncertainty(probs, class_dim=1):
    """U1: 1 - (q_top1 - q_top2).  High = uncertain."""
    top2 = torch.topk(probs, 2, dim=class_dim).values
    return 1.0 - (top2.select(class_dim, 0) - top2.select(class_dim, 1))


def entropy_uncertainty(probs, class_dim=1, eps=1e-8):
    """U2: normalised predictive entropy  H(q) = -sum q log q / log(4)  (in [0,1])."""
    n = probs.shape[class_dim]
    return -(probs * torch.log(probs.clamp_min(eps))).sum(class_dim) / float(np.log(n))


def enable_mc_dropout(model):
    """Switch ONLY dropout layers to train mode (normalisation stays in eval). Returns number of dropout layers.
    Raises ComponentUnavailable if the model has no trained dropout (design: mark N/A or train a dedicated variant)."""
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) and m.p > 0:
            m.train(); n += 1
    if n == 0:
        raise ComponentUnavailable("U3 N/A: backbone has no dropout layers that were trained with p>0")
    return n


@torch.no_grad()
def mc_dropout_probs(forward_fn_on_patch, x, model, n_samples=8):
    """x: (B,C,D,H,W). Returns mean probs, predictive entropy of the mean, and mutual information (epistemic part)."""
    enable_mc_dropout(model)
    ps = torch.stack([F.softmax(forward_fn_on_patch(x).float(), 1) for _ in range(n_samples)])
    model.eval()
    mean = ps.mean(0)
    h_mean = entropy_uncertainty(mean)
    h_each = torch.stack([entropy_uncertainty(p) for p in ps]).mean(0)
    return mean, h_mean, (h_mean - h_each).clamp_min(0)


# ------------------------------------------------------------------ oracle (analysis only)
def ORACLE_error_map(pred, gt, allow_oracle=False):
    """U6. Uses ground truth. Upper bound for analysis ONLY; never call from an inference path."""
    if not allow_oracle:
        raise PermissionError("ORACLE_error_map uses ground truth: pass allow_oracle=True only inside an explicitly labelled analysis.")
    return (np.asarray(pred) != np.asarray(gt)).astype(np.float32)


# ------------------------------------------------------------------ U5: OOF error-risk
def assert_oof(case_fold, trained_on_folds, folds_of_cases):
    """Leakage guard for U5/R6: every case used to build error-risk labels must have been predicted by a backbone that did NOT train on its fold."""
    bad = [c for c in folds_of_cases if case_fold[c] in trained_on_folds[c]]
    if bad:
        raise RuntimeError(f"OOF violation: {len(bad)} cases predicted by a model trained on their own fold, e.g. {bad[:3]}")
    return True


def voxel_features(probs, extra=None):
    """Inference-time voxel features for the error-risk head: [max prob, margin, entropy] (+ optional extra maps). probs (B,4,D,H,W)."""
    mx = probs.max(1).values
    feats = [mx, margin_uncertainty(probs), entropy_uncertainty(probs)]
    if extra is not None:
        feats += list(extra)
    return torch.stack(feats, 1)


def fit_error_risk(features, errors, max_samples=500_000, seed=0):
    """features (N,F) numpy from OOF predictions only; errors (N,) {0,1}.  Returns a fitted sklearn model."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed)
    if len(features) > max_samples:
        sel = rng.choice(len(features), max_samples, replace=False); features, errors = features[sel], errors[sel]
    return HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(features, errors)
