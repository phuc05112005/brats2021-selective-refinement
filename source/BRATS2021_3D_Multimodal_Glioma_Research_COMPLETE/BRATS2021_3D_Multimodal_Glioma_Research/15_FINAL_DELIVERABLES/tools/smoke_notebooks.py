"""LOCAL SMOKE HARNESS (not research): runs the notebooks' own code cells on a SYNTHETIC BraTS-like TAR in a fake /kaggle tree, on CPU, with shrunken hyper-parameters.
It proves the code paths/chaining work; it produces NO research results.   Usage: python smoke_notebooks.py <step>   (steps: sha 01 02 03 04 05 ...)"""
import json, os, shutil, sys, tarfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "10_SHARED_SOURCE")); sys.path.insert(0, str(Path(__file__).parent))
from local_notebook_runner import run_notebook

KIN, KWORK = Path("/kaggle/input"), Path("/kaggle/working")
TAR = KIN / "brats-2021-task1" / "BraTS2021_Training_Data.tar"
SHA_FILE = Path("/tmp/synth_locked_sha.txt")


def synth_sha():
    import pandas as pd
    from brats_core import tar_io, splits
    idx, _ = tar_io.build_tar_index(TAR); lk = tar_io.lookup_from_index(idx); ids = sorted(idx.patient_id.unique())
    with tarfile.open(TAR) as t:
        man, _ = tar_io.label_audit(t, lk, ids, progress=0)
    man.to_csv("/tmp/synth_nosplit.csv", index=False)
    sha, _ = splits.rebuild_split_from_manifest("/tmp/synth_nosplit.csv", "/tmp/synth_split.csv")
    SHA_FILE.write_text(sha); return sha


PRELUDE = '''
import brats_core.constants as K, brats_core.splits as S
sha = open("/tmp/synth_locked_sha.txt").read().strip()
K.SPLIT_SHA256 = sha; S.SPLIT_SHA256 = sha; S.verify_split_file.__defaults__ = (sha,)
import brats_core.experiment as _E
_E.SPLIT_SHA256 = sha; _E.run_experiment.__defaults__ = tuple(sha if d == "7c90939dc1495685ed8d84dc35f6cbfb75205fabcce8465750b28dfc98d9b75e" else d for d in _E.run_experiment.__defaults__)
'''
PRELUDE += """
_orig_ev = _E.evaluate_ids
_E.evaluate_ids = lambda model, ids, *a, **k: _orig_ev(model, list(ids)[:6], *a, **k)      # HARNESS ONLY: evaluate 6 cases to keep CPU smoke tests fast
"""


def nbpath(name):
    return next(ROOT.glob(f"*/{name}.ipynb"))


def go(name, replace=None, env=None, prelude=PRELUDE, quiet=False):
    ok, ns, log = run_notebook(nbpath(name), env=env or {"BRATS_OUT_ROOT": str(KWORK)}, replace=replace or {}, prelude=prelude, quiet=quiet)
    chk = ns.get("CHECKS")
    if chk is not None:
        bad = [r for r in chk.rows if r["PASS/FAIL"] == "FAIL"]
        print(f"\n== {name}: cells ran OK={ok} | checks={len(chk.rows)} FAIL={[(r['Check name'], r['Actual']) for r in bad]}")
    return ok, ns


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "sha":
        print(synth_sha())
    if step == "01":
        ok, ns = go("BRATS_E0_Recovery_and_Validation", quiet=False)
        d = KIN / "brats2021-research-manifests"; d.mkdir(exist_ok=True)
        for f in ("split.csv", "data_manifest.csv", "brats2021_tar_index.csv", "train_volume_thresholds.json", "split_sha256.txt"):
            shutil.copy(KWORK / "brats_e0_recovery" / f, d / f)
        print("copied manifests ->", d)
    if step == "02":
        go("BRATS_E1_Preprocessing_Pilot_Validation", quiet=False)
    if step == "01b":      # branch A: split.csv already available as an input
        go("BRATS_E0_Recovery_and_Validation", quiet=True)
    if step == "03":
        ok, ns = go("BRATS_E1_Full_Preprocessing", quiet=False)
        d = KIN / "brats-e1-preprocessed"
        if d.exists(): shutil.rmtree(d)
        shutil.copytree(KWORK / "brats_e1_full", d, ignore=shutil.ignore_patterns("*.zip"))
        print("copied E1 full ->", d)
    if step == "04":     # E2 on CPU with tiny shapes: verifies the code path only (GPU checks are expected to FAIL here)
        rep = {"(96, 96, 96)": "(32, 32, 32)", '"patch_sweep": [64, 96, 128]': '"patch_sweep": [32, 48]', '"base_filters": 16': '"base_filters": 4',
               '"steps": 300': '"steps": 6', '"steps": 1500, "val_every": 500': '"steps": 6, "val_every": 3', "N_OVERFIT, N_PILOT, N_VAL_MON = 8, 32, 4": "N_OVERFIT, N_PILOT, N_VAL_MON = 4, 8, 2",
               "range(16)": "range(4)", "num_workers=2": "num_workers=0"}
        go("BRATS_E2_Training_Pilot", replace=rep, quiet=False)
    if step in ("05",):
        go("BRATS_TN1_1_Backbone_Search", replace={"MAX_RUNS_THIS_SESSION = 2": "MAX_RUNS_THIS_SESSION = 6", "num_workers": "num_workers"}, quiet=False)
    if step == "chain":
        import time as _t
        CFGDIR = KIN / "brats-configs"; RP = {"MAX_RUNS_THIS_SESSION = 2": "MAX_RUNS_THIS_SESSION = 20"}
        def lock(name, d): (CFGDIR / name).write_text(json.dumps(d)); print("LOCK", name, d)
        res = {}
        for nb, nxt in (("BRATS_TN1_1_Backbone_Search", ("lock_TN1_1.json", {"backbone": "B1"})),
                        ("BRATS_TN1_2_Context_Search", ("lock_TN1_2.json", {"backbone": "B1", "context": "C1"})),
                        ("BRATS_TN1_3_Refinement_Search", ("lock_TN1_3.json", {"backbone": "B1", "context": "C1", "refiner": "R3", "refiner_kwargs": {"band_mm": 2.0}})),
                        ("BRATS_TN2_1_Fusion_Search", ("lock_TN2_1.json", {"backbone": "B1", "context": "C1", "refiner": "R3", "refiner_kwargs": {"band_mm": 2.0}, "fusion": "F2"})),
                        ("BRATS_TN2_2_MRI_Modality_Guidance", None)):
            t = _t.time(); ok, ns = go(nb, replace=RP, quiet=False); res[nb] = (ok, round(_t.time() - t))
            if nxt: lock(*nxt)
            sys.stdout.flush()
        runs = KWORK / "brats_tn2_2_guidance" / "runs"
        print("TN2.2 runs dir:", [p.name for p in runs.iterdir()][:20] if runs.exists() else list(KWORK.glob("brats_tn2_2*")))
        print(res)
    if step == "chain2":
        import time as _t, glob
        from brats_core import lock as _lock
        CFGDIR = KIN / "brats-configs"; RP = {"MAX_RUNS_THIS_SESSION = 2": "MAX_RUNS_THIS_SESSION = 20"}
        for name, src in (("tn2-2-output", "brats_tn2_2_guidance"), ("tn1-1-output", "brats_tn1_1_backbone")):
            srcdir = next(KWORK.glob(src.split("_")[0] + "_" + src.split("_")[1] + "_" + src.split("_")[2] + "*")) / "runs"
            dst = KIN / name / "runs"
            if dst.exists(): shutil.rmtree(dst)
            shutil.copytree(srcdir, dst); print("copied", srcdir, "->", dst)
        tags = sorted(p.name for p in (KIN / "tn2-2-output" / "runs").iterdir() if (p / "checkpoint_best.pth").exists())
        tag = next(t for t in tags if "_R3_F2_M8_" in t); print("run_tag:", tag)
        (CFGDIR / "lock_TN2_2.json").write_text(json.dumps({"backbone": "B1", "context": "C1", "refiner": "R3", "refiner_kwargs": {"band_mm": 2.0}, "fusion": "F2", "guidance": "M8", "run_tag": tag}))
        b1 = next(p for p in (KIN / "tn1-1-output" / "runs").iterdir() if "_B1_" in p.name)
        _lock.create_lock(CFGDIR / "final_model.json", "Ours(SMOKE)", {"backbone": "B1", "context": "C1", "refiner": "R3", "refiner_kwargs": {"band_mm": 2.0}, "fusion": "F2", "guidance": "M8"}, {"S18": KIN / "tn2-2-output" / "runs" / tag / "checkpoint_best.pth", "S01": b1 / "checkpoint_best.pth"},
                          "CE+Dice", {"overlap": 0.5}, "none", "none", ["mdice"], "smoke")
        res = {}
        for nb in (("BRATS_TN2_3_Uncertainty_Evaluation", "BRATS_TN2_4_Selective_Refinement") if not os.environ.get("SKIP_TN2") else ()) + ("BRATS_TN3_1_Benchmark", "BRATS_TN3_2_Ablation", "BRATS_TN3_3_Robustness_and_Missing_Modality",
                   "BRATS_TN3_4_External_Testing", "BRATS_TN3_5_Additional_Metrics_and_Compute", "BRATS_TN4_MultiSeed_Statistics", "BRATS_TN5_XAI_and_Error_Analysis", "BRATS_Final_Reproducibility_Report"):
            if os.environ.get("START") and nb < os.environ["START"] and not nb.startswith("BRATS_TN3") and not nb.startswith("BRATS_TN4") and not nb.startswith("BRATS_TN5") and not nb.startswith("BRATS_Final"):
                continue
            t = _t.time(); ok, ns = go(nb, replace=RP, quiet=False); res[nb] = (ok, round(_t.time() - t)); sys.stdout.flush()
        print(res)
    if step == "tn5":
        go("BRATS_TN5_XAI_and_Error_Analysis", replace={"MAX_RUNS_THIS_SESSION = 2": "MAX_RUNS_THIS_SESSION = 20"}, quiet=False)
