"""One experiment = one config. Builds the model, trains on TRAIN patients only, evaluates on VALIDATION, writes every artifact.
Test is never touched unless cfg.final_locked_eval=True (explicit, logged)."""
import json, time
from dataclasses import dataclass, asdict, field
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .constants import SPLIT_SHA256, LR, WEIGHT_DECAY, MAX_STEPS, SW_OVERLAP
from .splits import verify_split_file, ids_of, assert_ids_in_split
from .components import build_backbone, build_context, ModalityFusion, n_params, BACKBONES, param_matched_cnn_context, bottleneck_channels
from .refinement import RefinedSegmenter
from .losses import CEDiceLoss, CEDiceBoundaryLoss
from .data import PatchDataset, load_case
from .inference import sliding_window_probs
from .metrics import evaluate_case
from .repro import set_seed, env_info, RunRecord, new_run_id, sha256_file, git_commit, sha256_obj
from .train import train


@dataclass
class ExperimentConfig:
    exp_id: str
    backbone: str = "B1"
    context: str = "C0"
    refiner: str = "R0"          # R0 none | R1 boundary loss | R2 residual | R3 boundary gate | R4 entropy gate | R5 boundary+entropy | R6 error-risk
    fusion: str = "F0"
    guidance: str = "M8"
    seed: int = 11
    patch: tuple = (96, 96, 96)
    max_steps: int = MAX_STEPS
    val_every: int = 1000
    grad_accum: int = 1
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    base_filters: int = 16
    dropout: float = 0.0
    boundary_lambda: float = 0.05
    band_mm: float = 4.0
    topk_frac: float = None
    combine: str = "max"
    context_kwargs: dict = field(default_factory=dict)
    n_val_cases_during_training: int = 20      # fixed VALIDATION subset used for periodic checkpoint selection (see OPEN_QUESTIONS Q3)
    amp: bool = True
    num_workers: int = 2
    zero_channels: tuple = ()                    # modality ablation by retraining (TN3.3 part 1)
    final_locked_eval: bool = False             # must stay False until the final model is locked (final_model.yaml)

    def tag(self):
        """Unique run name. Tunables that differ from their defaults are appended, so two configs can never share a directory."""
        import hashlib
        ex = []
        if self.context_kwargs: ex.append("ck" + hashlib.sha1(json.dumps(self.context_kwargs, sort_keys=True).encode()).hexdigest()[:5])
        if self.refiner == "R1": ex.append(f"lam{self.boundary_lambda}")
        if self.refiner in ("R3", "R5") and self.band_mm != 4.0: ex.append(f"band{self.band_mm:g}")
        if self.topk_frac: ex.append(f"top{self.topk_frac}")
        if self.combine != "max": ex.append(self.combine)
        if self.dropout > 0: ex.append(f"do{self.dropout}")
        if self.zero_channels: ex.append("zc" + "".join(map(str, self.zero_channels)))
        if tuple(self.patch) != (96, 96, 96): ex.append(f"p{self.patch[0]}")
        if self.base_filters != 16: ex.append(f"bf{self.base_filters}")
        if self.max_steps != MAX_STEPS: ex.append(f"st{self.max_steps}")
        return "_".join([self.exp_id, self.backbone, self.context, self.refiner, self.fusion, self.guidance, f"s{self.seed}"] + ex)


GATE_OF = {"R0": None, "R1": None, "R2": "none", "R3": "boundary", "R4": "entropy", "R5": "boundary_entropy", "R6": "error_risk"}


CONTEXT_SUPPORTED_BACKBONES = {"B1", "B3"}


def build_model(cfg):
    ctx_mod = None
    if cfg.context.upper() != "C0":
        if cfg.backbone.upper() not in CONTEXT_SUPPORTED_BACKBONES:
            from .components import ComponentUnavailable
            raise ComponentUnavailable(
                f"context modules are implemented for {sorted(CONTEXT_SUPPORTED_BACKBONES)} only (got {cfg.backbone})"
            )
        ch = base_bottleneck_channels(cfg)
        ctx_mod = (param_matched_cnn_context(ch, cfg.context_kwargs["target_params"]) if cfg.context.upper() == "CM"      # CM = param-matched CNN control (A7)
                   else build_context(cfg.context, ch, **cfg.context_kwargs))
    bb = build_backbone(cfg.backbone, context=ctx_mod, base=cfg.base_filters, dropout=cfg.dropout)
    gate = GATE_OF[cfg.refiner]
    if gate is None:
        return RefinedSegmenter(bb, gate=None)
    return RefinedSegmenter(bb, fusion=ModalityFusion(cfg.fusion), gate=gate, guidance=cfg.guidance, band_mm=cfg.band_mm,
                            topk_frac=cfg.topk_frac, combine=cfg.combine)


def base_bottleneck_channels(cfg, depth=4):
    return bottleneck_channels(cfg.backbone, base=cfg.base_filters, depth=depth)


def build_loss(cfg):
    return CEDiceBoundaryLoss(cfg.boundary_lambda) if cfg.refiner == "R1" else CEDiceLoss()


def evaluate_ids(model, ids, npz_dir, patch, device, overlap=SW_OVERLAP, spacing=(1, 1, 1), amp=True, zero_channels=(), transform=None):
    rows = []
    model.eval()
    for cid in ids:
        image, seg, fg = load_case(Path(npz_dir) / f"{cid}.npz")
        if zero_channels:
            image[list(zero_channels)] = 0.0
        if transform is not None:                      # inference stress test hook (robustness.apply_stress)
            image = transform(image, fg)
        fwd = lambda x: (lambda o: o["final"] if isinstance(o, dict) else o)(model(x))
        t = time.time()
        probs = sliding_window_probs(fwd, image, patch, overlap=overlap, device=device, amp=amp)
        pred = probs.argmax(0).numpy().astype(np.uint8)
        r = evaluate_case(pred, seg, spacing); r.update(case_id=cid, infer_s=time.time() - t)
        rows.append(r)
    return pd.DataFrame(rows)


def run_experiment(cfg, split_csv, npz_dir, out_root, device="cuda", eval_split="val", split_sha=SPLIT_SHA256):
    """Returns summary dict; writes config.json, run_record.json, training_log.csv, checkpoints, per_patient_<split>.csv."""
    if eval_split == "test" and not cfg.final_locked_eval:
        raise PermissionError("TEST is locked. Set final_locked_eval=True only after final_model.yaml is frozen.")
    split_df = verify_split_file(split_csv, expected_sha=split_sha)                         # leakage guard 1: locked split by SHA256
    train_ids = ids_of(split_df, "train"); val_ids = ids_of(split_df, "val")
    assert_ids_in_split(train_ids, split_df, ("train",))
    avail = {p.stem for p in Path(npz_dir).glob("*.npz")}
    train_ids = [i for i in train_ids if i in avail]
    if not train_ids:
        raise FileNotFoundError("no TRAIN npz found; run E1 full preprocessing")
    run_dir = Path(out_root) / cfg.tag(); run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    model = build_model(cfg)
    rec = RunRecord(run_id=new_run_id(cfg.exp_id), model=cfg.tag(), seed=cfg.seed, config=json.loads(json.dumps(asdict(cfg), default=str)),
                    split_sha256=split_sha, manifest_sha256=sha256_obj(sorted(train_ids)), code_commit=git_commit(), env=env_info(),
                    lr=cfg.lr, grad_accum=cfg.grad_accum, n_params=n_params(model), status="running")
    rec.save(run_dir / "run_record.json")
    try:
        ds = PatchDataset(train_ids, npz_dir, cfg.patch, split_df, seed=cfg.seed, n_samples=cfg.max_steps * cfg.grad_accum, allowed=("train",), zero_channels=cfg.zero_channels)
        sub = [i for i in val_ids if i in avail][: cfg.n_val_cases_during_training]
        val_fn = (lambda m: {"mdice": float(evaluate_ids(m, sub, npz_dir, cfg.patch, device, amp=cfg.amp, zero_channels=cfg.zero_channels)["mdice"].mean())}) if sub else None
        fwd = (lambda m, x: m(x))
        res = train(model, build_loss(cfg), ds, run_dir, cfg.max_steps, val_fn, cfg.val_every, cfg.lr, cfg.weight_decay, cfg.grad_accum,
                    cfg.amp, device, cfg.num_workers, cfg.seed, model_forward=fwd)
        ck = torch.load(res["checkpoint_best"], map_location="cpu"); model.load_state_dict(ck["model"])
        model.to(device)
        ev_ids = [i for i in ids_of(split_df, eval_split) if i in avail]
        df = evaluate_ids(model, ev_ids, npz_dir, cfg.patch, device, amp=cfg.amp, zero_channels=cfg.zero_channels)
        df.insert(0, "model", cfg.tag()); df.insert(1, "seed", cfg.seed)
        df.to_csv(run_dir / f"per_patient_{eval_split}.csv", index=False)
        rec.optimizer_steps, rec.micro_batches, rec.checkpoint = res["optimizer_steps"], res["micro_batches"], res["checkpoint_best"]
        rec.peak_vram_gb, rec.runtime_s, rec.status = res["peak_vram_gb"], res["runtime_s"], "completed"
        rec.save(run_dir / "run_record.json")
        summary = {"run": cfg.tag(), "split": eval_split, "n_patients": len(df), "mdice": float(df.mdice.mean()), "mhd95": float(df.mhd95.mean()),
                   "dice_ET": float(df.dice_ET.mean()), "dice_TC": float(df.dice_TC.mean()), "dice_WT": float(df.dice_WT.mean()),
                   "n_params": rec.n_params, "step_time_median_s": res["step_time_median_s"], "peak_vram_gb": res["peak_vram_gb"], "runtime_s": res["runtime_s"]}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    except Exception as e:
        rec.status, rec.error = "failed", repr(e); rec.save(run_dir / "run_record.json")
        raise


def rank_candidates(df, key="mdice", tie=0.002, hd="mhd95", vram="peak_vram_gb"):
    """Design rule: maximise mean validation mDSC; if difference <= 0.002 prefer lower mHD95, then lower VRAM. Returns sorted copy; keeps all losers."""
    import functools
    rows = df.to_dict("records")
    def cmp(a, b):
        if abs(a[key] - b[key]) > tie:
            return -1 if a[key] > b[key] else 1
        if a[hd] != b[hd]:
            return -1 if a[hd] < b[hd] else 1
        return -1 if a[vram] < b[vram] else (1 if a[vram] > b[vram] else 0)
    return pd.DataFrame(sorted(rows, key=functools.cmp_to_key(cmp)))


def gpu_hours_estimate(step_time_s, steps, n_runs, eval_minutes_per_run=0.0):
    """Arithmetic only. step_time_s MUST come from a measured pilot (E2)."""
    return n_runs * (step_time_s * steps / 3600.0 + eval_minutes_per_run / 60.0)


def config_from_record(record_config):
    d = dict(record_config)
    for k in ("patch", "zero_channels"):
        if k in d and isinstance(d[k], (list, tuple)):
            d[k] = tuple(d[k])
    return ExperimentConfig(**d)


def load_run_model(run_dir, device="cpu", which="checkpoint_best.pth"):
    """Rebuild the exact model of a finished run from run_record.json and load its best checkpoint. Returns (model, cfg)."""
    run_dir = Path(run_dir); rec = json.loads((run_dir / "run_record.json").read_text())
    cfg = config_from_record(rec["config"]); model = build_model(cfg)
    ck = torch.load(run_dir / which, map_location="cpu"); model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg