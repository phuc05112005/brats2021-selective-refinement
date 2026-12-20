"""Final-model lock (design 3.3.6): final_model.yaml/json freezes architecture, checkpoints (with SHA256), thresholds and policies BEFORE Test is opened."""
import json
from datetime import datetime, timezone
from pathlib import Path
from .repro import sha256_file

REQUIRED_CONFIG = ("backbone", "context", "refiner", "fusion", "guidance")      # architecture keys of "Ours" that downstream notebooks (ablation, robustness...) read
REQUIRED = ["name", "config", "checkpoints", "loss", "inference", "tta", "postprocess", "metrics", "validation_selection_evidence"]


def _check_config(config):
    miss = [k for k in REQUIRED_CONFIG if k not in (config or {})]
    if miss:
        raise ValueError(f"lock config thiếu khóa {miss}: sao chép đủ {list(REQUIRED_CONFIG)} từ lock_TN2_2.json đã duyệt (context_kwargs/refiner_kwargs nếu có).")


def create_lock(path, name, config, checkpoints, loss, inference, tta, postprocess, metrics, validation_selection_evidence, extra=None):
    _check_config(config)
    ck = {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in checkpoints.items()}
    doc = {"locked": True, "locked_at_utc": datetime.now(timezone.utc).isoformat(), "name": name, "config": config, "checkpoints": ck, "loss": loss,
           "inference": inference, "tta": tta, "postprocess": postprocess, "metrics": metrics, "validation_selection_evidence": validation_selection_evidence, **(extra or {})}
    Path(path).write_text(json.dumps(doc, indent=2, default=str))
    return doc


def verify_lock(path, checkpoint_root=None):
    """Raise if the lock is absent/incomplete/unlocked or any checkpoint hash differs. Returns the document."""
    p = Path(path)
    if not p.exists():
        raise PermissionError(f"{p} not found: Test evaluation is forbidden until the final model is locked (TN2 -> final_model).")
    doc = json.loads(p.read_text())
    if doc.get("locked") is not True:
        raise PermissionError("final model is not locked")
    miss = [k for k in REQUIRED if k not in doc]
    if miss:
        raise PermissionError(f"lock file incomplete: {miss}")
    try:
        _check_config(doc["config"])
    except ValueError as e:
        raise PermissionError(str(e))
    for k, v in doc["checkpoints"].items():
        path_k = Path(v["path"])
        if checkpoint_root is not None and not path_k.exists():
            hits = list(Path(checkpoint_root).rglob(path_k.name)); path_k = hits[0] if hits else path_k
        if not path_k.exists() or sha256_file(path_k) != v["sha256"]:
            raise PermissionError(f"checkpoint '{k}' missing or modified after lock ({path_k})")
    return doc
