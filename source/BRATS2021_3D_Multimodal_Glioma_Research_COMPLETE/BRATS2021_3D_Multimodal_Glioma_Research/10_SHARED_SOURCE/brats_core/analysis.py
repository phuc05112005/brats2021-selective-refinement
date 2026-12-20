"""Per-case analysis used by TN2.3 / TN2.4 / TN3.5: uncertainty suite, selective refinement prediction, region error groups."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from .components import ComponentUnavailable
from .inference import sliding_window_probs, tta_flip_probs
from .uncertainty import margin_uncertainty, entropy_uncertainty, mc_dropout_probs
from .metrics import calibration_metrics, error_detection_metrics, risk_coverage_curve, evaluate_case
from . import selective as S


def _coarse_fwd(model):
    return lambda x: (lambda o: o["coarse"] if isinstance(o, dict) else o)(model(x))


@torch.no_grad()
def uncertainty_suite(model, image, seg, fg, patch, device="cpu", kinds=("U1", "U2", "U4"), mc_samples=8, oracle=False, risk_map=None):
    """Compute coarse probabilities and evaluate each uncertainty score as an ERROR PREDICTOR (AUROC/AUPRC/AURC) + calibration (NLL/Brier/ECE).
    kinds: U1 margin, U2 entropy, U3 MC dropout (needs trained dropout), U4 flip-TTA variance, U5 external OOF risk map, U6 oracle (labelled)."""
    fwd = _coarse_fwd(model); model.eval()
    probs = sliding_window_probs(fwd, image, patch, device=device)
    pred = probs.argmax(0).numpy(); out = {"calibration": calibration_metrics(probs.numpy(), seg, fg), "scores": {}}
    p5 = probs.unsqueeze(0)
    maps = {}
    if "U1" in kinds: maps["U1"] = margin_uncertainty(p5)[0].numpy()
    if "U2" in kinds: maps["U2"] = entropy_uncertainty(p5)[0].numpy()
    if "U4" in kinds:
        _, var = tta_flip_probs(fwd, image, patch, device=device); maps["U4"] = var.numpy()
    if "U3" in kinds:
        mc = []
        for _ in range(mc_samples):
            from .uncertainty import enable_mc_dropout
            enable_mc_dropout(model); mc.append(sliding_window_probs(fwd, image, patch, device=device)); model.eval()
        mp = torch.stack(mc).mean(0); maps["U3"] = entropy_uncertainty(mp.unsqueeze(0))[0].numpy()
    if "U5" in kinds:
        if risk_map is None:
            raise ComponentUnavailable("U5 needs an OOF error-risk map")
        maps["U5"] = risk_map
    if "U6" in kinds:
        if not oracle:
            raise PermissionError("U6 is an oracle (uses GT). Pass oracle=True: analysis upper bound only.")
        maps["U6_ORACLE_UPPER_BOUND"] = (pred != seg).astype(np.float32)
    for k, m in maps.items():
        out["scores"][k] = error_detection_metrics(m, pred, seg, fg)
    out["pred"], out["maps"] = pred, maps
    return out


@torch.no_grad()
def selective_predict(model, image, patch, policy="boundary", budget=0.25, device="cpu", seed=0, score_how="mean", gt=None, allow_oracle=False,
                      gain_scores=None, risk_map=None):
    """Coarse logits by sliding window (backbone only), then the refiner on selected 32^3 cubes (+8 halo).  Returns dict(pred, info).
    policies: random | boundary | entropy | margin | error_risk(needs risk_map) | refinement_gain(needs gain_scores from OOF model) | oracle_gain(needs gt, allow_oracle).
    NOTE: the refiner uses InstanceNorm, so window-wise refinement is NOT numerically identical to dense refinement; `dense_pred` is returned for comparison."""
    if model.gate is None:
        raise ComponentUnavailable("model has no refiner")
    if getattr(model.fusion, "kind", "F0") == "F5":
        raise ComponentUnavailable("selective refinement with F5 (global pooled tokens) is not equivalent on windows; unsupported")
    model.eval(); t0 = time.perf_counter()
    z0 = sliding_window_probs(lambda x: model.backbone(x), image, patch, device=device, return_logits=True).unsqueeze(0)
    t_backbone = time.perf_counter() - t0
    x = torch.as_tensor(image, dtype=torch.float32).unsqueeze(0).to(device); z0 = z0.to(device)
    q = F.softmax(z0, 1); U, G = model.uncertainty_and_gate(q, risk_map)
    fused = model.fusion(model._guided(x)); inp = torch.cat([fused, q, U, G], 1)
    fg = (x.abs().sum(1)[0] > 0).cpu().numpy()
    cubes = S.brain_cubes(fg)
    score_maps = {"boundary": None, "entropy": entropy_uncertainty(q)[0].cpu().numpy(), "margin": margin_uncertainty(q)[0].cpu().numpy()}
    if policy == "boundary":
        from .refinement import predicted_boundary_band
        score_maps["boundary"] = predicted_boundary_band(q, model.band_mm, model.spacing)[0, 0].cpu().numpy()
    rng = None
    if policy == "random":
        rng = np.random.default_rng(seed); scores = np.zeros(len(cubes))
    elif policy in score_maps:
        scores = S.score_cubes(score_maps[policy], cubes, how=score_how)
    elif policy == "error_risk":
        if risk_map is None: raise ComponentUnavailable("error_risk policy needs OOF risk map")
        scores = S.score_cubes(risk_map.cpu().numpy()[0, 0] if torch.is_tensor(risk_map) else risk_map, cubes, how=score_how)
    elif policy == "refinement_gain":
        if gain_scores is None: raise ComponentUnavailable("refinement_gain needs scores from an OOF-trained gain model")
        scores = np.asarray(gain_scores)
    elif policy == "oracle_gain":
        if not allow_oracle or gt is None: raise PermissionError("oracle_gain uses GT: analysis only, pass allow_oracle=True and gt")
        dense = z0 + G * model.refiner(inp)
        scores = S.ORACLE_gain_scores(z0.argmax(1)[0].cpu().numpy(), dense.argmax(1)[0].cpu().numpy(), gt, cubes, allow_oracle=True)
    else:
        raise ValueError(policy)
    sel = S.select_top_budget(scores, budget, rng); chosen = [cubes[i] for i in sel]
    t1 = time.perf_counter()
    final, info = S.refine_selected(z0, inp, model.refiner, G, chosen)
    info.update(policy=policy, budget=budget, n_brain_cubes=len(cubes), t_backbone_s=t_backbone, t_refine_s=time.perf_counter() - t1)
    dense_pred = (z0 + G * model.refiner(inp)).argmax(1)[0].cpu().numpy()
    pred = final.argmax(1)[0].cpu().numpy()
    info["voxel_change_vs_dense"] = float((pred != dense_pred).mean())
    return {"pred": pred.astype(np.uint8), "dense_pred": dense_pred.astype(np.uint8), "coarse_pred": z0.argmax(1)[0].cpu().numpy().astype(np.uint8), "info": info}


def case_groups(row_gt_et_vox, row_gt_tc_vox, thresholds):
    """Design grouping from TRAIN-derived Q1 thresholds (labels used for evaluation grouping only)."""
    g = []
    if row_gt_et_vox == 0: g.append("ET_empty")
    elif row_gt_et_vox <= thresholds["et_q1"]: g.append("ET_small")
    else: g.append("ET_medium_large")
    if row_gt_tc_vox <= thresholds["tc_q1"]: g.append("TC_small")
    return g


def correction_stats(coarse_pred, final_pred, gt, mask=None):
    """Where did the refiner change the prediction, and was it right?  (GT used for EVALUATION only, after inference.)
    fixed: wrong->right, broken: right->wrong, still_wrong: wrong in both, changed: final != coarse."""
    c, f, g = (np.asarray(a) for a in (coarse_pred, final_pred, gt))
    m = np.ones(g.shape, bool) if mask is None else np.asarray(mask) > 0
    cw, fw = (c != g) & m, (f != g) & m
    return {"n_voxels": int(m.sum()), "coarse_errors": int(cw.sum()), "final_errors": int(fw.sum()), "fixed": int((cw & ~fw).sum()), "broken": int((~cw & fw).sum()),
            "still_wrong": int((cw & fw).sum()), "changed": int(((c != f) & m).sum()), "net_gain": int(cw.sum() - fw.sum())}


def gate_error_overlap(gate, coarse_pred, gt, mask=None):
    """How well does a (prediction-only) gate cover the coarse errors?  precision = share of gated voxels that are coarse errors; recall = share of coarse errors inside the gate."""
    g = np.asarray(gate) > 0.5; err = np.asarray(coarse_pred) != np.asarray(gt)
    if mask is not None:
        m = np.asarray(mask) > 0; g, err = g & m, err & m
    tp = int((g & err).sum()); ng, ne = int(g.sum()), int(err.sum())
    base = ne / max(int((np.asarray(mask) > 0).sum()) if mask is not None else err.size, 1)
    prec = tp / ng if ng else float("nan"); rec = tp / ne if ne else float("nan")
    return {"gate_fraction": ng / max(g.size, 1), "gate_precision": prec, "gate_recall": rec, "error_base_rate": base, "enrichment": (prec / base) if (ng and base > 0) else float("nan")}


@torch.no_grad()
def patch_gate_diagnostics(model, ids, npz_dir, split_df, patch, device="cpu", n_patches=20, seed=0, allowed=("val",)):
    """Patch-level diagnostics on tumour-centred patches of VALIDATION cases: gate coverage/enrichment and fixed/broken counts."""
    from .data import PatchDataset
    ds = PatchDataset(ids, npz_dir, patch, split_df, seed=seed, n_samples=n_patches, allowed=allowed, augment_on=False, p_tumor=1.0)
    rows = []; model.eval()
    for i in range(len(ds)):
        it = ds[i]; out = model(it["image"][None].to(device))
        c, f = out["coarse"].argmax(1)[0].cpu().numpy(), out["final"].argmax(1)[0].cpu().numpy(); gt = it["seg"].numpy(); fg = (it["image"].abs().sum(0) > 0).numpy()
        r = {"case_id": it["case_id"], **correction_stats(c, f, gt, fg)}
        if "gate" in out:
            r.update(gate_error_overlap(out["gate"][0, 0].cpu().numpy(), c, gt, fg))
        rows.append(r)
    import pandas as pd
    return pd.DataFrame(rows)


def evaluate_prediction_dir(pred_dir, ids, npz_dir, meta_dir, pattern="{cid}.nii.gz", spacing=(1, 1, 1)):
    """Evaluate predictions made by an EXTERNAL pipeline (nnU-Net v2, MedNeXt...) saved as NIfTI in NATIVE space with labels 0/1/2/4, against the E1 NPZ ground truth,
    using exactly the same metric code. Missing predictions are reported as failures (never silently skipped)."""
    import nibabel as nib, pandas as pd
    from pathlib import Path
    from .spatial import load_meta, native_to_crop
    from .data import load_case
    rows = []
    for cid in ids:
        f = Path(pred_dir) / pattern.format(cid=cid)
        if not f.exists():
            rows.append({"case_id": cid, "status": "missing_prediction"}); continue
        meta = load_meta(Path(meta_dir) / f"{cid}.json"); pred = native_to_crop(np.asarray(nib.load(str(f)).dataobj).astype(np.uint8), meta)
        _, seg, _ = load_case(Path(npz_dir) / f"{cid}.npz"); r = evaluate_case(pred, seg, spacing); r.update(case_id=cid, status="evaluated"); rows.append(r)
    return pd.DataFrame(rows)
