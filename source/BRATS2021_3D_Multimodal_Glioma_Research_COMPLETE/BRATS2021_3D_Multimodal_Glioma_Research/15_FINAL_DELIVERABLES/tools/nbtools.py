"""Helpers shared by the notebook builders."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def md(t):
    return nbf.v4.new_markdown_cell(t.strip("\n"))


def code(t):
    return nbf.v4.new_code_cell(t.strip("\n"))


SETUP = r'''
# CELL — Cấu hình đường dẫn và import mã nguồn dùng chung (brats_core)
import sys, json, time, os, shutil, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=UserWarning)

def _find_src():
    roots = [Path("/kaggle/input"), Path("/kaggle/working"), Path.cwd(), Path.cwd().parent, Path.cwd().parent / "10_SHARED_SOURCE"]
    roots += [Path(r) for r in os.environ.get("BRATS_EXTRA_ROOTS", "").split(os.pathsep) if r]
    for root in roots:
        if root.exists():
            hits = list(root.rglob("brats_core/__init__.py"))
            if hits:
                return hits[0].parent.parent
    raise ImportError('Không tìm thấy brats_core. Hãy Add Input -> Kaggle Dataset "brats-core-src" (xem KAGGLE_SETUP_GUIDE.md).')

sys.path.insert(0, str(_find_src()))
from brats_core.kaggle_utils import env_report, CheckTable, find_one, find_dir_containing

NB_NAME = "@@NB@@"
OUT = Path(os.environ.get("BRATS_OUT_ROOT", "/kaggle/working")) / "@@OUT@@"     # thư mục output RIÊNG của notebook này
OUT.mkdir(parents=True, exist_ok=True)
CHECKS = CheckTable(NB_NAME)
print("Output dir:", OUT)
'''

FINAL = r'''
# CELL — Tổng kết PASS/FAIL, manifest artifact (SHA256) và đóng gói ZIP
verdict = CHECKS.show()
(OUT / "checks.json").write_text(json.dumps({"notebook": NB_NAME, "verdict": verdict, "rows": CHECKS.rows}, indent=2))
from brats_core.repro import artifact_manifest, zip_dir, env_info
(OUT / "env.json").write_text(json.dumps(env_info(), indent=2))
artifact_manifest(OUT, OUT / "artifact_manifest.csv")
ZIP = zip_dir(OUT, OUT.parent / f"{OUT.name}.zip")
print("ZIP:", ZIP, "|", round(ZIP.stat().st_size / 1e6, 1), "MB")
if verdict != "PASS":
    print("\n>>> KHÔNG sang notebook tiếp theo khi tổng thể còn FAIL. Xem các dòng FAIL ở trên.")
'''

ENV = r'''
# CELL — Kiểm tra môi trường (Python / PyTorch / CUDA / GPU / dung lượng / RAM)
ENV = env_report()
CHECKS.add("python/torch import", "ok", f"py {ENV['python']} torch {ENV['torch']}", ENV["torch"] is not None or @@NEED_TORCH_OPTIONAL@@, critical=False)
@@GPU_CHECK@@
'''


def setup_cells(nb_name, out_name, need_gpu=False):
    s = SETUP.replace("@@NB@@", nb_name).replace("@@OUT@@", out_name)
    gpu = ('CHECKS.add("GPU available", "True", ENV["cuda_available"], ENV["cuda_available"])' if need_gpu
           else 'CHECKS.add("GPU available (optional here)", "any", ENV["cuda_available"], True, critical=False)')
    e = ENV.replace("@@NEED_TORCH_OPTIONAL@@", "False" if need_gpu else "True").replace("@@GPU_CHECK@@", gpu)
    return [code(s), code(e)]


def save(nb_cells, path, nb_title):
    nb = nbf.v4.new_notebook(); nb.cells = nb_cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                   "brats_project": {"title": nb_title}}
    nbf.validate(nb)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(path))
    return path


def header(title, goal, background, inputs, outputs, nxt_prereq=None):
    cells = [md(f"# {title}\n\n**Mục tiêu nghiên cứu của notebook:** {goal}")]
    cells.append(md("## Kiến thức nền (dành cho người mới)\n\n" + background))
    cells.append(md("## Notebook này làm gì và vì sao cần làm\n\n" + goal))
    cells.append(md("## Đầu vào cần Add Input trên Kaggle\n\n" + inputs))
    cells.append(md("## Đầu ra của notebook này\n\n" + outputs))
    return cells


def footer(next_text):
    return [md("## Hướng dẫn chính xác bước tiếp theo\n\n" + next_text)]
