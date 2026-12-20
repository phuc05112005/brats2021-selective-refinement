"""Evaluation metrics (numpy/scipy only).  All inputs are CONTIGUOUS labels (0..3) unless stated.

ET-empty convention (design): both empty -> Dice=1, HD95=0 (ASSD=0, NSD=1); exactly one empty -> Dice=0,
HD95=ASSD=fixed FOV diagonal penalty, NSD=0.  Flags `*_empty_gt`, `*_empty_pred`, `*_penalized` are always reported so that
averages can be reported with and without penalised cases.  HD95 = max(P95(pred->gt), P95(gt->pred)) over surface voxels.
"""
import numpy as np
from scipy import ndimage as ndi
from .constants import REGIONS, HD95_PENALTY_MM, NSD_TOLERANCES_MM
from .labels import region_masks

_S6 = ndi.generate_binary_structure(3, 1)


def dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    sp, sg = pred.sum(), gt.sum()
    if sp == 0 and sg == 0:
        return 1.0
    return float(2.0 * (pred & gt).sum() / (sp + sg))


def _bbox_union(a, b, margin=2):
    idx = np.argwhere(a | b)
    lo = np.maximum(idx.min(0) - margin, 0); hi = np.minimum(idx.max(0) + 1 + margin, a.shape)
    return tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))


def _surface(m):
    return m & ~ndi.binary_erosion(m, structure=_S6, border_value=0)


def surface_distances(pred, gt, spacing=(1.0, 1.0, 1.0)):
    """Directed surface distances (mm) pred->gt and gt->pred. Both masks must be non-empty."""
    sl = _bbox_union(pred, gt)
    p, g = pred[sl].astype(bool), gt[sl].astype(bool)
    sp, sg = _surface(p), _surface(g)
    d_to_g = ndi.distance_transform_edt(~sg, sampling=spacing)
    d_to_p = ndi.distance_transform_edt(~sp, sampling=spacing)
    return d_to_g[sp], d_to_p[sg]


def boundary_metrics(pred, gt, spacing=(1.0, 1.0, 1.0), tolerances=NSD_TOLERANCES_MM, penalty=HD95_PENALTY_MM):
    pred, gt = pred.astype(bool), gt.astype(bool)
    ep, eg = not pred.any(), not gt.any()
    out = {"empty_gt": eg, "empty_pred": ep, "penalized": (ep != eg)}
    if ep and eg:
        out.update(hd95=0.0, assd=0.0, **{f"nsd{int(t)}": 1.0 for t in tolerances}); return out
    if ep != eg:
        out.update(hd95=penalty, assd=penalty, **{f"nsd{int(t)}": 0.0 for t in tolerances}); return out
    d_pg, d_gp = surface_distances(pred, gt, spacing)
    out["hd95"] = float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))
    n = len(d_pg) + len(d_gp)
    out["assd"] = float((d_pg.sum() + d_gp.sum()) / n)
    for t in tolerances:
        out[f"nsd{int(t)}"] = float(((d_pg <= t).sum() + (d_gp <= t).sum()) / n)
    return out


def lesion_detection(pred, gt, connectivity=3):
    """Cluster-level sensitivity / precision. A GT lesion is detected if any predicted voxel overlaps it; a predicted
    lesion is a TP if it overlaps any GT voxel.  connectivity=3 -> 26-neighbourhood (to be locked on Validation)."""
    st = ndi.generate_binary_structure(3, connectivity)
    lg, ng = ndi.label(gt.astype(bool), structure=st)
    lp, npred = ndi.label(pred.astype(bool), structure=st)
    sens = float("nan") if ng == 0 else float(len(np.unique(lg[(lg > 0) & pred.astype(bool)])) / ng)
    prec = float("nan") if npred == 0 else float(len(np.unique(lp[(lp > 0) & gt.astype(bool)])) / npred)
    return {"lesion_sens": sens, "lesion_prec": prec, "n_gt_lesions": int(ng), "n_pred_lesions": int(npred)}


def evaluate_case(pred, gt, spacing=(1.0, 1.0, 1.0)):
    """pred, gt: contiguous label volumes (X,Y,Z). Returns flat dict of per-region metrics."""
    P, G = region_masks(pred), region_masks(gt)
    vox_ml = float(np.prod(spacing)) / 1000.0
    row = {}
    for r in REGIONS:
        p, g = P[r], G[r]
        row[f"dice_{r}"] = dice(p, g)
        for k, v in boundary_metrics(p, g, spacing).items():
            row[f"{k}_{r}"] = v
        for k, v in lesion_detection(p, g).items():
            row[f"{k}_{r}"] = v
        row[f"fp_ml_{r}"] = float((p & ~g).sum() * vox_ml)
        row[f"fn_ml_{r}"] = float((~p & g).sum() * vox_ml)
        row[f"pred_ml_{r}"] = float(p.sum() * vox_ml); row[f"gt_ml_{r}"] = float(g.sum() * vox_ml)
        row[f"vol_err_ml_{r}"] = abs(row[f"pred_ml_{r}"] - row[f"gt_ml_{r}"])
        row[f"has_fp_{r}"] = bool((p & ~g).any()) if not g.any() else np.nan
    row["mdice"] = float(np.mean([row[f"dice_{r}"] for r in REGIONS]))
    row["mhd95"] = float(np.mean([row[f"hd95_{r}"] for r in REGIONS]))
    return row


# ---------------------------------------------------------------- calibration & error detection
def calibration_metrics(probs, gt, mask=None, n_bins=15, max_voxels=2_000_000, seed=0):
    """probs (4,X,Y,Z) softmax, gt (X,Y,Z) contiguous labels. Voxel-level NLL, Brier, ECE inside `mask` (brain)."""
    C = probs.shape[0]
    p = probs.reshape(C, -1); y = gt.reshape(-1).astype(np.int64)
    if mask is not None:
        keep = mask.reshape(-1) > 0; p, y = p[:, keep], y[keep]
    if p.shape[1] > max_voxels:
        sel = np.random.default_rng(seed).choice(p.shape[1], max_voxels, replace=False); p, y = p[:, sel], y[sel]
    eps = 1e-8
    nll = float(-np.log(np.clip(p[y, np.arange(p.shape[1])], eps, 1)).mean())
    onehot = np.zeros_like(p); onehot[y, np.arange(p.shape[1])] = 1
    brier = float(((p - onehot) ** 2).sum(0).mean())
    conf, pred = p.max(0), p.argmax(0); correct = (pred == y).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {"nll": nll, "brier": brier, "ece": float(ece), "voxel_error_rate": float(1 - correct.mean())}


def error_detection_metrics(uncertainty, pred, gt, mask=None, max_voxels=500_000, seed=0):
    """Does the uncertainty score rank wrong voxels above right ones?  AUROC / AUPRC / risk-coverage / AURC.
    Undefined (NaN) when there are no errors or only errors inside the mask."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    u = uncertainty.reshape(-1).astype(np.float64); err = (pred != gt).reshape(-1)
    if mask is not None:
        keep = mask.reshape(-1) > 0; u, err = u[keep], err[keep]
    if len(u) > max_voxels:
        sel = np.random.default_rng(seed).choice(len(u), max_voxels, replace=False); u, err = u[sel], err[sel]
    out = {"err_rate": float(err.mean()), "err_auroc": np.nan, "err_auprc": np.nan, "aurc": np.nan}
    if err.any() and (~err).any():
        out["err_auroc"] = float(roc_auc_score(err, u)); out["err_auprc"] = float(average_precision_score(err, u))
        order = np.argsort(u, kind="stable")
        risk = np.cumsum(err[order]) / np.arange(1, len(u) + 1)      # risk when keeping the k most-certain voxels
        out["aurc"] = float(risk.mean())
    return out


def risk_coverage_curve(uncertainty, pred, gt, mask=None, n_points=101, max_voxels=500_000, seed=0):
    u = uncertainty.reshape(-1).astype(np.float64); err = (pred != gt).reshape(-1)
    if mask is not None:
        keep = mask.reshape(-1) > 0; u, err = u[keep], err[keep]
    if len(u) > max_voxels:
        sel = np.random.default_rng(seed).choice(len(u), max_voxels, replace=False); u, err = u[sel], err[sel]
    order = np.argsort(u, kind="stable"); risk = np.cumsum(err[order]) / np.arange(1, len(u) + 1)
    cov = np.linspace(0.01, 1.0, n_points); idx = np.clip((cov * len(u)).astype(int) - 1, 0, len(u) - 1)
    return cov, risk[idx]
