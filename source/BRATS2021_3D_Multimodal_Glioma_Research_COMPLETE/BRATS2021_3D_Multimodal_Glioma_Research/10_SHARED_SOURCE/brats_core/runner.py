"""Grid runner with resume + honest status: completed | NOT_RUN (component unavailable) | failed. Never writes a fake row."""
import json, time, traceback
from dataclasses import asdict, replace
from pathlib import Path
import pandas as pd
from .components import ComponentUnavailable
from .experiment import ExperimentConfig, run_experiment, rank_candidates


def expand_seeds(cfgs, seeds):
    return [replace(c, seed=s) for c in cfgs for s in seeds]


def run_grid(cfgs, split_csv, npz_dir, out_root, results_csv, device="cuda", eval_split="val", stop_on_error=False, **kw):
    """Runs configs sequentially. Resumes: a config whose summary.json exists is not re-run. Appends one row per config to results_csv."""
    out_root = Path(out_root); out_root.mkdir(parents=True, exist_ok=True); rows = []
    for i, cfg in enumerate(cfgs, 1):
        run = out_root / cfg.tag(); done = run / "summary.json"
        print(f"[{i}/{len(cfgs)}] {cfg.tag()}")
        if done.exists():
            row = {**json.loads(done.read_text()), "status": "completed", "reused": True}
        else:
            try:
                row = {**run_experiment(cfg, split_csv, npz_dir, out_root, device=device, eval_split=eval_split, **kw), "status": "completed", "reused": False}
            except ComponentUnavailable as e:
                row = {"run": cfg.tag(), "status": "NOT_RUN", "reason": str(e)}
            except Exception as e:
                row = {"run": cfg.tag(), "status": "failed", "reason": repr(e), "trace": traceback.format_exc()[-1500:]}
                if stop_on_error:
                    _append(results_csv, cfg, row); raise
        _append(results_csv, cfg, row); rows.append(row)
    return pd.DataFrame(rows)


def _append(path, cfg, row):
    """Append one row; the CSV is rewritten with the UNION of columns (rows of different status have different columns -> a plain append would misalign them).
    A run tag that is already present is not appended again (resume must not duplicate rows)."""
    d = {"exp_id": cfg.exp_id, "backbone": cfg.backbone, "context": cfg.context, "refiner": cfg.refiner, "fusion": cfg.fusion,
         "guidance": cfg.guidance, "seed": cfg.seed, **row}
    df = pd.DataFrame([d]); p = Path(path)
    if p.exists():
        old = pd.read_csv(p)
        if "run" in old and d.get("run") in set(old["run"].dropna()) and row.get("reused"):
            return
        df = pd.concat([old, df], ignore_index=True, sort=False)
    df.to_csv(p, index=False)


def write_selection(results_df, path, group_cols=("config_id", "backbone", "context", "refiner", "fusion", "guidance"), n_top=2, control=None):
    """Design rule: rank by mean validation mDSC; ties (<=0.002) -> lower mHD95 -> lower VRAM. Stores top-n AND all losers; a human must confirm."""
    ok = results_df[results_df.status == "completed"].copy()
    if ok.empty:
        raise ValueError("no completed runs to rank")
    ok["config_id"] = ok["run"].str.replace(r"_s\d+(?=_|$)", "", regex=True)       # run tag without the seed: tunables (lambda, band, kernel...) stay separate configs
    agg = ok.groupby(list(group_cols)).agg(mdice=("mdice", "mean"), mhd95=("mhd95", "mean"), peak_vram_gb=("peak_vram_gb", "mean"), n_seeds=("seed", "nunique")).reset_index()
    agg["peak_vram_gb"] = agg["peak_vram_gb"].fillna(0.0)
    ranked = rank_candidates(agg)
    out = {"rule": "max mean val mDSC; tie<=0.002 -> lower mHD95 -> lower VRAM", "ranked": ranked.to_dict("records"), "top": ranked.head(n_top).to_dict("records"),
           "chosen": ranked.iloc[0].to_dict(), "control": control, "confirmed_by_human": False}
    Path(path).write_text(json.dumps(out, indent=2, default=str))
    return ranked


def load_confirmed(path, key="chosen"):
    """Read a selection file that a HUMAN has confirmed (confirmed_by_human=true). Returns the chosen row (dict)."""
    d = json.loads(Path(path).read_text())
    if d.get("confirmed_by_human") is not True:
        raise PermissionError(f"{path}: selection not confirmed. Review the ranking with your supervisor, set confirmed_by_human=true (and optionally edit 'chosen'), then attach the file.")
    chosen = d.get(key) or d["top"][0]
    return chosen
