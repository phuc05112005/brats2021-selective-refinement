import numpy as np, pandas as pd, pytest
from conftest import synthetic_manifest, synthetic_volume
from brats_core import data, metrics, splits
from brats_core.constants import HD95_PENALTY_MM


def test_extract_patch_padding_and_window():
    a = np.arange(5 * 5 * 5, dtype=np.float32).reshape(5, 5, 5)
    p = data.extract_patch(a, [-1, 0, 3], (4, 4, 4))
    assert p.shape == (4, 4, 4) and p[0].sum() == 0 and p[1, 0, 1] == a[0, 0, 4]


def test_tumor_centered_fraction_and_retention():
    img, seg, fg = synthetic_volume((64, 64, 64))
    rng = np.random.default_rng(0); used = []; ret = []
    for _ in range(400):
        _, ps, start, u = data.sample_patch(img, seg, fg, (32, 32, 32), rng); used.append(u)
        if u:
            ret.append((ps > 0).any())
    assert 0.40 < np.mean(used) < 0.60
    assert all(ret)                      # tumour-centred patches always contain tumour
    r = data.patch_retention(seg, [16, 16, 16], (32, 32, 32)); assert 0 <= r["WT"] <= 1


def test_center_crop_would_miss_tumour_but_sampler_does_not():
    img, seg, fg = synthetic_volume((96, 96, 96)); seg[:] = 0; seg[5:12, 5:12, 5:12] = 3   # off-centre ET
    assert data.patch_retention(seg, [32, 32, 32], (32, 32, 32))["ET"] == 0.0
    rng = np.random.default_rng(1); hits = sum((data.sample_patch(img, seg, np.ones_like(fg), (32, 32, 32), rng, 1.0)[1] == 3).any() for _ in range(20))
    assert hits == 20


def _write_cases(tmp, ids, dtype=np.float16):
    for i, cid in enumerate(ids):
        img, seg, fg = synthetic_volume(seed=i)
        np.savez_compressed(tmp / f"{cid}.npz", image=img.astype(dtype), seg=seg, foreground=fg)


def test_patch_dataset_guard_and_determinism(tmp_path):
    m = synthetic_manifest(); m["split"] = splits.make_patient_split(m)
    tr, va = splits.ids_of(m, "train")[:4], splits.ids_of(m, "val")[:2]
    _write_cases(tmp_path, tr + va)
    with pytest.raises(splits.SplitError):
        data.PatchDataset(tr + va[:1], tmp_path, (32, 32, 32), m, n_samples=4)          # validation id in training set -> refuse
    ds = data.PatchDataset(tr, tmp_path, (32, 32, 32), m, seed=5, n_samples=6)
    a, b = ds[3], ds[3]
    import torch
    assert torch.equal(a["image"], b["image"]) and torch.equal(a["seg"], b["seg"]) and a["image"].dtype == torch.float32
    assert a["image"].shape == (4, 32, 32, 32) and a["seg"].shape == (32, 32, 32)
    with pytest.raises(FileNotFoundError):
        data.PatchDataset(["BraTS2021_99999"], tmp_path, (32, 32, 32), m.assign(split="train").iloc[[0]].assign(case_id="BraTS2021_99999"))


def test_load_case_missing_key(tmp_path):
    np.savez(tmp_path / "x.npz", image=np.zeros((4, 2, 2, 2)))
    with pytest.raises(KeyError):
        data.load_case(tmp_path / "x.npz")


# ----------------------------------------------------------------- metrics
def cube(shape, lo, hi):
    m = np.zeros(shape, bool); m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True; return m


def test_dice_basic_and_empty_rules():
    a = cube((20, 20, 20), (2, 2, 2), (10, 10, 10)); assert metrics.dice(a, a) == 1.0
    e = np.zeros_like(a)
    assert metrics.dice(e, e) == 1.0 and metrics.dice(a, e) == 0.0
    b = metrics.boundary_metrics(e, e); assert b["hd95"] == 0 and b["nsd1"] == 1 and not b["penalized"]
    b = metrics.boundary_metrics(a, e); assert b["hd95"] == HD95_PENALTY_MM and b["nsd2"] == 0 and b["penalized"] and b["empty_gt"]


def test_hd95_known_shift():
    a = cube((40, 40, 40), (10, 10, 10), (20, 20, 20)); b = cube((40, 40, 40), (13, 10, 10), (23, 20, 20))
    m = metrics.boundary_metrics(a, b, spacing=(1, 1, 1))
    assert abs(m["hd95"] - 3.0) < 0.6 and m["assd"] > 0
    m2 = metrics.boundary_metrics(a, b, spacing=(2, 2, 2)); assert m2["hd95"] > 1.8 * m["hd95"]      # spacing respected
    assert metrics.boundary_metrics(a, a)["hd95"] == 0 and metrics.boundary_metrics(a, a)["nsd1"] == 1


def test_nsd_tolerance_monotone():
    a = cube((40, 40, 40), (10, 10, 10), (20, 20, 20)); b = cube((40, 40, 40), (11, 10, 10), (21, 20, 20))
    m = metrics.boundary_metrics(a, b); assert m["nsd2"] >= m["nsd1"]


def test_lesion_detection():
    gt = cube((40, 40, 40), (2, 2, 2), (6, 6, 6)) | cube((40, 40, 40), (20, 20, 20), (26, 26, 26))
    pr = cube((40, 40, 40), (3, 3, 3), (6, 6, 6)) | cube((40, 40, 40), (30, 2, 2), (34, 6, 6))
    r = metrics.lesion_detection(pr, gt)
    assert r["lesion_sens"] == 0.5 and r["lesion_prec"] == 0.5 and r["n_gt_lesions"] == 2
    assert np.isnan(metrics.lesion_detection(pr, np.zeros_like(gt))["lesion_sens"])


def test_evaluate_case_perfect_and_columns():
    _, seg, _ = synthetic_volume()
    r = metrics.evaluate_case(seg, seg)
    assert r["mdice"] == 1.0 and r["mhd95"] == 0 and r["fp_ml_ET"] == 0 and r["vol_err_ml_WT"] == 0
    for k in ("dice_ET", "hd95_TC", "nsd1_WT", "nsd2_ET", "assd_WT", "lesion_sens_ET", "lesion_prec_TC"):
        assert k in r


def test_et_empty_case_reports_fp():
    _, seg, _ = synthetic_volume(); gt = seg.copy(); gt[gt == 3] = 1       # GT has no ET
    r = metrics.evaluate_case(seg, gt)
    assert r["empty_gt_ET"] and r["dice_ET"] == 0.0 and r["penalized_ET"] and r["has_fp_ET"] in (True, 1.0)
    assert r["fp_ml_ET"] > 0


def test_calibration_perfect_and_wrong():
    _, seg, fg = synthetic_volume()
    oh = np.eye(4, dtype=np.float32)[seg].transpose(3, 0, 1, 2)
    soft = oh * 0.97 + 0.01
    c = metrics.calibration_metrics(soft, seg, fg); assert c["nll"] < 0.1 and c["ece"] < 0.05 and c["voxel_error_rate"] == 0
    wrong = np.roll(oh, 1, axis=0) * 0.97 + 0.01
    c2 = metrics.calibration_metrics(wrong, seg, fg); assert c2["nll"] > 2 and c2["ece"] > 0.5


def test_error_detection_informative_vs_random():
    rng = np.random.default_rng(0); gt = rng.integers(0, 4, (30, 30, 30)); pred = gt.copy()
    flip = rng.random(gt.shape) < 0.1; pred[flip] = (pred[flip] + 1) % 4
    good = metrics.error_detection_metrics(flip.astype(float) + 0.01 * rng.random(gt.shape), pred, gt)
    rand = metrics.error_detection_metrics(rng.random(gt.shape), pred, gt)
    assert good["err_auroc"] > 0.99 and abs(rand["err_auroc"] - 0.5) < 0.05 and good["aurc"] < rand["aurc"]
    none = metrics.error_detection_metrics(rng.random(gt.shape), gt, gt)
    assert np.isnan(none["err_auroc"])                       # undefined when there are no errors -> NaN, not a fake number
    cov, risk = metrics.risk_coverage_curve(flip.astype(float), pred, gt); assert risk[0] < risk[-1]
