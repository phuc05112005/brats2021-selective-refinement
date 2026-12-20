"""Static validation of all notebooks (master prompt PHẦN XIII items 1-7, 13-15). Usage: python validate_project.py"""
import ast, importlib, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "10_SHARED_SOURCE"))
import nbformat

KNOWN_ARTIFACTS = {"split.csv", "data_manifest.csv", "data_manifest_nosplit.csv", "brats2021_tar_index.csv", "BraTS2021_Training_Data.tar", "training_budget.json", "lock_TN1_1.json", "lock_TN1_2.json",
                   "lock_TN1_3.json", "lock_TN2_1.json", "lock_TN2_2.json", "final_model.json", "run_record.json", "content_hashes.csv", "benchmark_per_patient.csv", "train_volume_thresholds.json",
                   "literature.csv", "checks.json", "*.npz", "cases"}
ALIASES = {"splits": "brats_core.splits", "runner": "brats_core.runner", "E": "brats_core.experiment", "C": "brats_core.components", "repro": "brats_core.repro", "profiling": "brats_core.profiling",
           "analysis": "brats_core.analysis", "tar_io": "brats_core.tar_io", "spatial": "brats_core.spatial", "data": "brats_core.data", "labels": "brats_core.labels", "metrics": "brats_core.metrics",
           "inference": "brats_core.inference", "L": "brats_core.losses", "stats": "brats_core.stats", "xai": "brats_core.xai", "RB": "brats_core.robustness", "external": "brats_core.external",
           "lock": "brats_core.lock", "D_": "brats_core.data"}
BUILTIN_OK = {"get_ipython", "display", "ENV", "In", "Out"}


def code_of(cell):
    return "\n".join(l for l in cell.source.splitlines() if not l.lstrip().startswith(("!", "%")))


def main():
    nbs = sorted(ROOT.glob("*/*.ipynb")); problems = []; report = []
    expected = 19
    if len(nbs) != expected:
        problems.append(f"expected {expected} notebooks, found {len(nbs)}")
    arts_used = set()
    for p in nbs:
        nb = nbformat.read(str(p), as_version=4); nbformat.validate(nb); name = p.stem
        codes = [code_of(c) for c in nb.cells if c.cell_type == "code"]; src = "\n\n".join(codes)
        # 2/3 syntax
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            problems.append(f"{name}: SYNTAX {e}"); continue
        # undefined names (pyflakes)
        from pyflakes.api import check
        from pyflakes.reporter import Reporter
        import io
        out, err = io.StringIO(), io.StringIO(); check(src, name, Reporter(out, err)); msgs = out.getvalue().splitlines()
        und = [m for m in msgs if "undefined name" in m and not any(f"'{b}'" in m for b in BUILTIN_OK)]
        problems += [f"{name}: {m}" for m in und]
        # 4 imports / attributes of brats_core
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("brats_core"):
                try:
                    mod = importlib.import_module(node.module)
                except Exception as e:
                    problems.append(f"{name}: cannot import {node.module}: {e}"); continue
                for a in node.names:
                    if not hasattr(mod, a.name):
                        try:
                            importlib.import_module(f"{node.module}.{a.name}")
                        except Exception:
                            problems.append(f"{name}: brats_core name missing: {node.module}.{a.name}")
        for m in re.finditer(r"\b(" + "|".join(ALIASES) + r")\.([A-Za-z_]\w*)", src):
            al, attr = m.groups()
            if al in ("C", "E", "L", "D_", "RB", "lock", "data", "labels", "stats", "metrics") and not re.search(rf"\b{al}\s*=|import .* as {al}\b|\b{al}\b.*import", src):
                continue                                           # alias not bound to the library in this notebook
            try:
                mod = importlib.import_module(ALIASES[al])
            except Exception:
                continue
            bound = re.search(rf"(from brats_core import [^\n]*\b{al}\b|from brats_core\.\w+ import [^\n]*\b{al}\b|import brats_core\.\w+ as {al}\b|from brats_core import \w+ as {al}\b)", src) or al in ("E", "C", "L", "D_", "RB")
            if bound and not hasattr(mod, attr) and not attr.startswith("__"):
                problems.append(f"{name}: {al}.{attr} not found in {ALIASES[al]}")
        # 13 input/output verification cells + final table
        if "CheckTable" not in src or "CHECKS.show()" not in src:
            problems.append(f"{name}: missing PASS/FAIL table")
        if "zip_dir" not in src:
            problems.append(f"{name}: missing ZIP packaging")
        if "find_one(" not in src and "find_dir_containing(" not in src and "E1_Preprocessing_Pilot" not in name:
            problems.append(f"{name}: no input verification (find_one)")
        # 15 hard-coded local paths
        if re.search(r"(/home/|/Users/|C:\\\\|C:/Users|/mnt/user-data)", src):
            problems.append(f"{name}: hard-coded local path")
        # artifact names
        for m in re.finditer(r'find_(?:one|dir_containing)\(\s*"([^"]+)"', src):
            arts_used.add(m.group(1))
        # 14 no cross-notebook variable use: covered by undefined-name check; markdown structure check
        md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
        for sect in ("Kiến thức nền", "Đầu vào cần Add Input", "Hướng dẫn chính xác bước tiếp theo", "Đầu ra"):
            if sect not in md:
                problems.append(f"{name}: missing markdown section '{sect}'")
        # cell order: setup first, final last code cell
        cells = [c for c in nb.cells if c.cell_type == "code"]
        if "_find_src" not in cells[0].source: problems.append(f"{name}: first code cell is not the setup cell")
        if "zip_dir" not in cells[-1].source: problems.append(f"{name}: last code cell is not the final PASS/FAIL+ZIP cell")
        report.append((name, len(nb.cells), len(cells)))
    unknown = sorted(a for a in arts_used if a not in KNOWN_ARTIFACTS)
    if unknown:
        problems.append(f"unknown artifact names used by find_one: {unknown}")
    print(f"{len(nbs)} notebooks parsed/validated")
    for r in report: print("  %-50s cells=%2d code=%2d" % r)
    print("artifact names referenced:", sorted(arts_used))
    if problems:
        print("\nPROBLEMS:"); [print(" -", x) for x in problems]; return 1
    print("\nNO PROBLEMS"); return 0


if __name__ == "__main__":
    sys.exit(main())
