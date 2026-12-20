import json, numpy as np, pandas as pd, pytest, torch
from conftest import synthetic_manifest, synthetic_volume
from brats_core import runner, lock, analysis, splits, experiment as E, components as C, refinement as R
from brats_core.components import ComponentUnavailable


def _setup(tmp_path, n_tr=3, n_va=2):
    m = synthetic_manifest(); m["split"] = splits.make_patient_split(m)
    csv = tmp_path / "split.csv"; m[["case_id", "split", "has_et", "vox_et", "vox_wt"]].to_csv(csv, index=False)
    tr, va = splits.ids_of(m, "train")[:n_tr], splits.ids_of(m, "val")[:n_va]; npz = tmp_path / "npz"; npz.mkdir()
    for i, cid in enumerate(tr + va):
        img, seg, fg = synthetic_volume((40, 40, 40), seed=i); np.savez_compressed(npz / f"{cid}.npz", image=img.astype(np.float16), seg=seg, foreground=fg)
    return csv, splits.sha256_file(csv), npz, va


def test_runner_statuses_resume_and_selection(tmp_path):
    csv, sha, npz, va = _setup(tmp_path)
    base = dict(patch=(32, 32, 32), max_steps=2, val_every=2, base_filters=4, n_val_cases_during_training=1, amp=False, num_workers=0)
    cfgs = [E.ExperimentConfig(exp_id="T", backbone="B1", **base), E.ExperimentConfig(exp_id="T", backbone="B4", **base), E.ExperimentConfig(exp_id="T", backbone="B1", context="C1", **base)]
    res = tmp_path / "res.csv"
    df = runner.run_grid(cfgs, csv, npz, tmp_path / "runs", res, device="cpu", split_sha=sha)
    assert df.status.tolist() == ["completed", "NOT_RUN", "completed"] and "external" in df.reason.iloc[1]     # B4 honest NOT_RUN, no fake metrics
    assert pd.isna(df.mdice.iloc[1])
    df2 = runner.run_grid(cfgs[:1], csv, npz, tmp_path / "runs", res, device="cpu", split_sha=sha); assert df2.reused.iloc[0]      # resume
    allr = pd.read_csv(res); assert len(allr) == 3                       # resume must not duplicate the reused row
    b4 = allr[allr.backbone == "B4"].iloc[0]; assert b4.status == "NOT_RUN" and "external" in b4.reason and pd.isna(b4.mdice)      # columns must not be misaligned
    assert allr[allr.status == "completed"].mdice.notna().all() and allr[allr.status == "completed"].reason.isna().all()
    ranked = runner.write_selection(allr, tmp_path / "sel.json"); sel = json.loads((tmp_path / "sel.json").read_text())
    assert sel["confirmed_by_human"] is False and len(sel["top"]) == 2 and "B4" not in set(ranked.backbone)
    assert len(runner.expand_seeds(cfgs[:1], [11, 23, 47])) == 3


def test_modality_ablation_zero_channels_applied(tmp_path):
    csv, sha, npz, va = _setup(tmp_path)
    from brats_core.data import PatchDataset
    m = pd.read_csv(csv); tr = [i for i in splits.ids_of(m, "train") if (npz / f"{i}.npz").exists()]
    ds = PatchDataset(tr, npz, (32, 32, 32), m, n_samples=2, zero_channels=(3,), augment_on=False)
    assert float(ds[0]["image"][3].abs().sum()) == 0 and float(ds[0]["image"][1].abs().sum()) > 0


def test_stress_hook_changes_metrics(tmp_path):
    from brats_core import robustness
    csv, sha, npz, va = _setup(tmp_path); m = C.UNet3D(base=4, depth=2)
    a = E.evaluate_ids(m, va[:1], npz, (32, 32, 32), "cpu"); b = E.evaluate_ids(m, va[:1], npz, (32, 32, 32), "cpu", transform=lambda im, fg: robustness.apply_stress("missing_t1ce", im, fg))
    assert len(a) == len(b) == 1


FULL_CFG = {"backbone": "B1", "context": "C0", "refiner": "R0", "fusion": "F0", "guidance": "M8"}


def test_lock_requires_architecture_keys(tmp_path):
    ck = tmp_path / "m.pth"; ck.write_bytes(b"w")
    with pytest.raises(ValueError):
        lock.create_lock(tmp_path / "l.json", "Ours", {"fill": "..."}, {"s": ck}, "l", {}, "n", "n", [], "e")


def test_lock_workflow(tmp_path):
    ck = tmp_path / "m.pth"; ck.write_bytes(b"weights")
    with pytest.raises(PermissionError):
        lock.verify_lock(tmp_path / "final_model.json")
    p = tmp_path / "final_model.json"
    doc = lock.create_lock(p, "Ours", FULL_CFG, {"ours_s11": ck}, "ce+dice", {"patch": 96}, "none", "none", ["mdice"], "tn2_selection.json")
    assert lock.verify_lock(p)["locked"] is True
    ck.write_bytes(b"tampered")
    with pytest.raises(PermissionError):
        lock.verify_lock(p)                                                   # checkpoint changed after lock -> refuse
    d = json.loads(p.read_text()); d["locked"] = False; ck.write_bytes(b"weights"); p.write_text(json.dumps(d))
    with pytest.raises(PermissionError):
        lock.verify_lock(p)


def test_uncertainty_suite_and_oracle_guard():
    img, seg, fg = synthetic_volume((40, 40, 40)); m = R.RefinedSegmenter(C.UNet3D(base=4, depth=2, dropout=0.2), gate=None)
    out = analysis.uncertainty_suite(m, img, seg, fg, (32, 32, 32), kinds=("U1", "U2", "U3", "U4"), mc_samples=2)
    assert set(out["scores"]) == {"U1", "U2", "U3", "U4"} and {"nll", "brier", "ece"} <= set(out["calibration"])
    with pytest.raises(PermissionError):
        analysis.uncertainty_suite(m, img, seg, fg, (32, 32, 32), kinds=("U6",))
    o = analysis.uncertainty_suite(m, img, seg, fg, (32, 32, 32), kinds=("U6",), oracle=True)
    assert "U6_ORACLE_UPPER_BOUND" in o["scores"] and o["scores"]["U6_ORACLE_UPPER_BOUND"]["err_auroc"] > 0.99      # oracle is a perfect error detector
    with pytest.raises(ComponentUnavailable):
        analysis.uncertainty_suite(m, img, seg, fg, (32, 32, 32), kinds=("U5",))
    with pytest.raises(ComponentUnavailable):
        analysis.uncertainty_suite(R.RefinedSegmenter(C.UNet3D(base=4, depth=2), gate=None), img, seg, fg, (32, 32, 32), kinds=("U3",))     # no dropout -> N/A


@pytest.mark.parametrize("policy", ["random", "boundary", "entropy", "margin"])
def test_selective_predict_policies(policy):
    img, seg, fg = synthetic_volume((64, 64, 64))
    m = R.RefinedSegmenter(C.UNet3D(base=4, depth=2), fusion=C.ModalityFusion("F2"), gate="entropy", guidance="M8")
    for p in m.refiner.net[-1].parameters():
        torch.nn.init.normal_(p, std=0.05)
    out = analysis.selective_predict(m, img, (32, 32, 32), policy=policy, budget=0.25)
    info = out["info"]
    assert out["pred"].shape == seg.shape and info["n_cubes_refined"] >= 1 and info["n_cubes_refined"] <= info["n_brain_cubes"]
    assert 0 < info["voxel_fraction_processed_with_halo"] <= 1.3 and 0 <= info["voxel_change_vs_dense"] <= 1
    full = analysis.selective_predict(m, img, (32, 32, 32), policy="margin", budget=1.0); assert full["info"]["n_cubes_refined"] == full["info"]["n_brain_cubes"]


def test_selective_guards():
    img, seg, fg = synthetic_volume((64, 64, 64))
    m = R.RefinedSegmenter(C.UNet3D(base=4, depth=2), gate="boundary")
    for pol in ("error_risk", "refinement_gain"):
        with pytest.raises(ComponentUnavailable):
            analysis.selective_predict(m, img, (32, 32, 32), policy=pol)
    with pytest.raises(PermissionError):
        analysis.selective_predict(m, img, (32, 32, 32), policy="oracle_gain", gt=seg)
    with pytest.raises(ComponentUnavailable):
        analysis.selective_predict(R.RefinedSegmenter(C.UNet3D(base=4, depth=2), gate=None), img, (32, 32, 32))
    with pytest.raises(ComponentUnavailable):
        analysis.selective_predict(R.RefinedSegmenter(C.UNet3D(base=4, depth=2), fusion=C.ModalityFusion("F5"), gate="none"), img, (32, 32, 32))
    o = analysis.selective_predict(m, img, (32, 32, 32), policy="oracle_gain", gt=seg, allow_oracle=True); assert o["info"]["policy"] == "oracle_gain"


def test_case_groups():
    th = {"et_q1": 7000, "tc_q1": 12000}
    assert analysis.case_groups(0, 5000, th) == ["ET_empty", "TC_small"] and analysis.case_groups(20000, 40000, th) == ["ET_medium_large"]


def test_native_to_crop_is_inverse_of_restore():
    from test_spatial import make_case
    from brats_core import spatial
    for code in ("LPS", "RAS", "ASL", "PIR"):
        nii, seg, aff = make_case(code); _, seg_c, _, meta = spatial.preprocess_case(nii)
        native, _ = spatial.restore_volume(seg_c, meta, native_labels=True)
        assert np.array_equal(spatial.native_to_crop(native, meta), seg_c) and np.array_equal(native, seg)


def test_evaluate_external_prediction_dir(tmp_path):
    import nibabel as nib
    from test_spatial import make_case
    from brats_core import spatial
    nii, seg, aff = make_case("LPS"); img, seg_c, fg, meta = spatial.preprocess_case(nii)
    np.savez_compressed(tmp_path / "C1.npz", image=img, seg=seg_c, foreground=fg); (tmp_path / "C1.json").write_text(json.dumps(meta))
    nib.save(nib.Nifti1Image(seg.astype(np.uint8), aff), str(tmp_path / "C1.nii.gz"))            # perfect external prediction in native space
    df = analysis.evaluate_prediction_dir(tmp_path, ["C1", "C2"], tmp_path, tmp_path)
    assert df.set_index("case_id").status.to_dict() == {"C1": "evaluated", "C2": "missing_prediction"} and df.mdice.iloc[0] == 1.0


def test_correction_and_gate_stats():
    gt = np.zeros((10, 10, 10), int); gt[:5] = 1; coarse = gt.copy(); coarse[0, :2] = 0; coarse[9, :2] = 1      # 2 rows missing + 2 rows false
    final = coarse.copy(); final[0, :2] = 1; final[8, :2] = 1                                                   # fixes one error type, breaks some voxels elsewhere
    s = analysis.correction_stats(coarse, final, gt)
    assert s["fixed"] == 20 and s["broken"] == 20 and s["net_gain"] == 0 and s["changed"] == 40
    gate = np.zeros_like(gt); gate[0] = 1; o = analysis.gate_error_overlap(gate, coarse, gt)
    assert o["gate_recall"] == 0.5 and o["enrichment"] > 1


def test_param_matched_control_and_load_run_model(tmp_path):
    csv, sha, npz, va = _setup(tmp_path)
    base = dict(patch=(32, 32, 32), max_steps=2, val_every=2, base_filters=4, n_val_cases_during_training=1, amp=False, num_workers=0)
    ref = E.ExperimentConfig(exp_id="LR", context="C2", **base); target = C.n_params(E.build_model(ref).backbone.context)
    cm = E.ExperimentConfig(exp_id="LR", context="CM", context_kwargs={"target_params": target}, **base)
    m = E.build_model(cm); assert abs(C.n_params(m.backbone.context) - target) / target <= 0.05
    E.run_experiment(E.ExperimentConfig(exp_id="LR", refiner="R3", fusion="F2", context="C1", **base), csv, npz, tmp_path / "runs", device="cpu", split_sha=sha)
    run = next((tmp_path / "runs").iterdir()); model, cfg = E.load_run_model(run)
    assert cfg.refiner == "R3" and cfg.patch == (32, 32, 32) and model.gate == "boundary"
    d = analysis.patch_gate_diagnostics(model, va, npz, pd.read_csv(csv), (32, 32, 32), n_patches=3)
    assert len(d) == 3 and {"fixed", "broken", "gate_recall"} <= set(d.columns)


def test_run_tags_are_unique_for_different_tunables():
    kw = dict(exp_id="T")
    cfgs = [E.ExperimentConfig(context="C2", context_kwargs={"k": 5}, **kw), E.ExperimentConfig(context="C2", context_kwargs={"k": 7}, **kw),
            E.ExperimentConfig(refiner="R1", boundary_lambda=0.01, **kw), E.ExperimentConfig(refiner="R1", boundary_lambda=0.1, **kw),
            E.ExperimentConfig(refiner="R3", band_mm=2.0, **kw), E.ExperimentConfig(refiner="R3", band_mm=8.0, **kw),
            E.ExperimentConfig(refiner="R4", topk_frac=0.1, **kw), E.ExperimentConfig(refiner="R4", **kw), E.ExperimentConfig(zero_channels=(3,), **kw), E.ExperimentConfig(**kw)]
    tags = [c.tag() for c in cfgs]; assert len(set(tags)) == len(tags), tags


def test_load_confirmed_requires_human(tmp_path):
    p = tmp_path / "sel.json"; p.write_text(json.dumps({"confirmed_by_human": False, "top": [{"backbone": "B1"}], "chosen": {"backbone": "B1"}}))
    with pytest.raises(PermissionError):
        runner.load_confirmed(p)
    p.write_text(json.dumps({"confirmed_by_human": True, "top": [{"backbone": "B1"}], "chosen": {"backbone": "B3"}}))
    assert runner.load_confirmed(p)["backbone"] == "B3"


def test_nnunet_splits_contains_no_test_ids():
    m = synthetic_manifest(); m["split"] = splits.make_patient_split(m); s = splits.to_nnunet_splits(m)
    assert len(s) == 1 and len(s[0]["train"]) == 1000 and len(s[0]["val"]) == 125 and not (set(s[0]["train"]) | set(s[0]["val"])) & set(splits.ids_of(m, "test"))


def test_selection_keeps_hyperparameter_variants_separate(tmp_path):
    rows = []
    for lam, d in ((0.01, 0.80), (0.1, 0.83)):
        for seed in (11, 23):
            c = E.ExperimentConfig(exp_id="R", refiner="R1", boundary_lambda=lam, seed=seed)
            rows.append({"run": c.tag(), "status": "completed", "backbone": "B1", "context": "C0", "refiner": "R1", "fusion": "F0", "guidance": "M8", "seed": seed, "mdice": d, "mhd95": 5.0, "peak_vram_gb": 8.0})
    ranked = runner.write_selection(pd.DataFrame(rows), tmp_path / "s.json")
    assert len(ranked) == 2 and ranked.iloc[0].config_id.endswith("lam0.1") and ranked.iloc[0].n_seeds == 2
