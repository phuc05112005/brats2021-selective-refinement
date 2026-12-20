"""Reproducibility helpers: seeds, environment, run records, artifact manifest, checksums, zip."""
import hashlib, json, os, platform, random, shutil, subprocess, sys, time, uuid, zipfile
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def set_seed(seed, deterministic=False):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _ver(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return None


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": _ver("numpy"), "pandas": _ver("pandas"), "scipy": _ver("scipy"), "sklearn": _ver("sklearn"),
            "nibabel": _ver("nibabel"), "monai": _ver("monai"), "torch": _ver("torch"),
            "cuda_available": False, "gpu": None, "vram_gb": None, "torch_cuda": None}
    try:
        import torch
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            p = torch.cuda.get_device_properties(0)
            info["gpu"], info["vram_gb"] = p.name, round(p.total_memory / 1024**3, 2)
    except Exception:
        pass
    return info


def git_commit(root="."):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def new_run_id(prefix):
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"


@dataclass
class RunRecord:
    run_id: str
    model: str
    seed: int
    config: dict
    split_sha256: str
    manifest_sha256: str = None
    code_commit: str = None
    env: dict = field(default_factory=dict)
    optimizer: str = "AdamW"
    lr: float = None
    optimizer_steps: int = 0
    micro_batches: int = 0
    grad_accum: int = 1
    checkpoint: str = None
    peak_vram_gb: float = None
    runtime_s: float = None
    n_params: int = None
    status: str = "created"      # created | running | completed | failed
    error: str = None
    started_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, default=str)


def artifact_manifest(root, out_csv=None, exclude=("artifact_manifest.csv",)):
    import pandas as pd
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name not in exclude:
            rows.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    df = pd.DataFrame(rows, columns=["path", "bytes", "sha256"])
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df


def zip_dir(src_dir, zip_path):
    src_dir = Path(src_dir); zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and p != zip_path:
                z.write(p, p.relative_to(src_dir.parent))
    return zip_path
