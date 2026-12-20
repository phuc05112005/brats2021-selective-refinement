import json, numpy as np, pandas as pd, pytest, torch
from conftest import synthetic_manifest, synthetic_volume
from brats_core import stats, splits, experiment as E


def test_holm_matches_reference():
    adj, rej = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02]) and rej.tolist() == [True, False, False, True]


def test_bootstrap_and_wilcoxon_detect_real_shift_and_not_null():
    rng = np.random.default_rng(0); d = rng.normal(0.02, 0.03, 120)
    m, lo, hi = stats.bootstrap_ci(d, 2000); assert lo < m < hi and lo > 0
    assert stats.wilcoxon_signed_rank(d)["p_value"] < 1e-4
    null = rng.normal(0, 0.03, 120); assert stats.wilcoxon_signed_rank(null)["p_value"] > 0.01
    assert stats.wilcoxon_signed_rank(np.zeros(10))["p_value"] == 1.0
    es = stats.effect_sizes(d); assert es["cohen_dz"] > 0.4 and es["rank_biserial"] > 0.3


def test_compare_models_patient_unit_seed_averaging():
    rng = np.random.default_rng(0); ids = [f"p{i}" for i in range(60)]; base = rng.normal(0.8, 0.05, 60)
    rows = []
    for seed in (11, 23, 47):
        for name, shift in (("ours", 0.02), ("base", 0.0)):
            for i, c in enumerate(ids):
                rows.append({"model": name, "seed": seed, "case_id": c, "mdice": base[i] + shift + rng.normal(0, 0.01)})
    out = stats.compare_models(pd.DataFrame(rows), "ours", ["base"], ["mdice"], n_boot=500)
    assert out.n_patients.iloc[0] == 60 and out.mean_delta.iloc[0] > 0.01 and out["reject_holm_0.05"].iloc[0]   # n = patients, not 180


def test_rank_candidates_tie_rule():
    df = pd.DataFrame({"name": ["a", "b", "c"], "mdice": [0.850, 0.8485, 0.80], "mhd95": [6.0, 5.0, 4.0], "peak_vram_gb": [9, 8, 7]})
    assert E.rank_candidates(df).name.tolist()[:2] == ["b", "a"]       # |0.0015|<=0.002 -> lower HD95 wins; c is clearly worse


def test_gpu_hours_is_plain_arithmetic():
    assert abs(E.gpu_hours_estimate(1.0, 3600, 2) - 2.0) < 1e-9


@pytest.mark.parametrize("refiner,fusion", [("R0", "F0"), ("R1", "F0"), ("R3", "F1"), ("R5", "F3")])
def test_end_to_end_smoke_cpu(tmp_path, refiner, fusion):
    """Synthetic integration test: tiny volumes, 3 optimizer steps, CPU. NOT a research result."""
    m = synthetic_manifest(); m["split"] = splits.make_patient_split(m)
    csv = tmp_path / "split.csv"; m[["case_id", "split", "has_et", "vox_et", "vox_wt"]].to_csv(csv, index=False)
    sha = splits.sha256_file(csv)
    tr, va = splits.ids_of(m, "train")[:3], splits.ids_of(m, "val")[:2]
    npz = tmp_path / "npz"; npz.mkdir()
    for i, cid in enumerate(tr + va):
        img, seg, fg = synthetic_volume((40, 40, 40), seed=i); np.savez_compressed(npz / f"{cid}.npz", image=img.astype(np.float16), seg=seg, foreground=fg)
    cfg = E.ExperimentConfig(exp_id="SMOKE", refiner=refiner, fusion=fusion, patch=(32, 32, 32), max_steps=3, val_every=2, base_filters=4,
                             n_val_cases_during_training=1, amp=False, num_workers=0, band_mm=2.0)
    s = E.run_experiment(cfg, csv, npz, tmp_path / "runs", device="cpu", split_sha=sha)
    run = tmp_path / "runs" / cfg.tag()
    for f in ("run_record.json", "training_log.csv", "checkpoint_best.pth", "checkpoint_last.pth", "per_patient_val.csv", "summary.json"):
        assert (run / f).exists(), f
    rec = json.loads((run / "run_record.json").read_text())
    assert rec["status"] == "completed" and rec["optimizer_steps"] == 3 and rec["split_sha256"] == sha and rec["n_params"] > 0
    pp = pd.read_csv(run / "per_patient_val.csv"); assert set(pp.case_id) == set(va) and np.isfinite(pp.mdice).all() and s["n_patients"] == 2


def test_smoke_refuses_test_split_and_wrong_hash(tmp_path):
    m = synthetic_manifest(); m["split"] = splits.make_patient_split(m)
    csv = tmp_path / "split.csv"; m[["case_id", "split", "has_et", "vox_et", "vox_wt"]].to_csv(csv, index=False)
    cfg = E.ExperimentConfig(exp_id="X", patch=(32, 32, 32), max_steps=1)
    with pytest.raises(PermissionError):
        E.run_experiment(cfg, csv, tmp_path, tmp_path / "r", device="cpu", eval_split="test", split_sha=splits.sha256_file(csv))
    with pytest.raises(splits.SplitError):
        E.run_experiment(cfg, csv, tmp_path, tmp_path / "r", device="cpu")        # default = locked E0 hash; synthetic split must be refused
