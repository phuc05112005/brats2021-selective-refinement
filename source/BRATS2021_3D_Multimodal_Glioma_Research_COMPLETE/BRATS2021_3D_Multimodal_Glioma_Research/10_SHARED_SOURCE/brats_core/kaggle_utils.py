"""Kaggle helpers shared by every notebook: locate source/inputs, environment report, PASS/FAIL table."""
import os, shutil, sys
from pathlib import Path


def ensure_src_on_path(dataset_hint="brats-core-src"):
    """Make `import brats_core` work. Search /kaggle/input (attached 'brats-core-src' dataset), then the repo layout."""
    try:
        import brats_core  # noqa
        return Path(brats_core.__file__).parent
    except ImportError:
        pass
    cands = []
    for root in (Path("/kaggle/input"), Path("/kaggle/working"), Path.cwd(), Path.cwd().parent):
        if root.exists():
            cands += [p.parent for p in root.rglob("brats_core/__init__.py")]
    if not cands:
        raise ImportError("brats_core not found. Attach the Kaggle Dataset that contains 10_SHARED_SOURCE (see KAGGLE_SETUP_GUIDE.md).")
    sys.path.insert(0, str(cands[0]))
    import brats_core
    return Path(brats_core.__file__).parent


def _roots(roots):
    extra = [r for r in os.environ.get("BRATS_EXTRA_ROOTS", "").split(os.pathsep) if r]     # local debugging only
    return list(roots) + extra


def find_dir_containing(glob_pattern, dirname=None, roots=("/kaggle/input", "/kaggle/working"), required=True):
    """First directory (optionally named `dirname`) that contains at least one file matching glob_pattern."""
    for r in _roots(roots):
        if Path(r).exists():
            for d in sorted({p.parent for p in Path(r).rglob(glob_pattern)}):
                if dirname is None or d.name == dirname:
                    return d
    if required:
        raise FileNotFoundError(f"no directory with {glob_pattern} (name={dirname}) under {roots}")
    return None


def find_one(name_or_glob, roots=("/kaggle/input", "/kaggle/working"), required=True):
    hits = []
    for r in _roots(roots):
        if Path(r).exists():
            hits += list(Path(r).rglob(name_or_glob))
    if len(hits) == 0:
        if required:
            raise FileNotFoundError(f"'{name_or_glob}' not found under {roots}. Attach the dataset described in the notebook header.")
        return None
    if len(hits) > 1:
        print(f"[warn] {len(hits)} matches for {name_or_glob}; using {hits[0]}")
    return hits[0]


def env_report():
    from .repro import env_info
    info = env_info()
    du = shutil.disk_usage("/kaggle/working" if Path("/kaggle/working").exists() else ".")
    info["disk_free_gb"] = round(du.free / 1024**3, 2)
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 2)
    except Exception:
        info["ram_gb"] = None
    for k, v in info.items():
        print(f"{k:16s}: {v}")
    if not info["cuda_available"]:
        print("\n[WARNING] No GPU detected. CPU is fine for audit/unit tests; training/inference notebooks need a GPU (Settings -> Accelerator).")
    return info


class CheckTable:
    """Final PASS/FAIL table required by the master prompt. A failed critical check forbids an overall PASS."""
    def __init__(self, title):
        self.title, self.rows = title, []

    def add(self, name, expected, actual, passed, critical=True):
        self.rows.append({"Check name": name, "Expected": str(expected), "Actual": str(actual),
                          "PASS/FAIL": "PASS" if passed else "FAIL", "critical": critical})
        return bool(passed)

    def overall(self):
        return all(r["PASS/FAIL"] == "PASS" for r in self.rows if r["critical"])

    def show(self):
        import pandas as pd
        df = pd.DataFrame(self.rows).drop(columns="critical")
        with pd.option_context("display.max_colwidth", 80, "display.width", 200):
            print(df.to_string(index=False))
        verdict = "PASS" if self.overall() else "FAIL"
        print(f"\n{self.title}: OVERALL {verdict}")
        return verdict
