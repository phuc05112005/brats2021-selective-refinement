"""Build the delivery ZIP + ZIP_MANIFEST.txt (sha256 of every file). Excludes caches/outputs."""
import hashlib, shutil, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; NAME = ROOT.name
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "BRATS2021_3D_Multimodal_Glioma_Research_COMPLETE.zip"
EXC = ("__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".DS_Store")
files = sorted(p for p in ROOT.rglob("*") if p.is_file() and not any(e in p.parts or p.name == e for e in EXC) and p.suffix != ".pyc" and p.name != "ZIP_MANIFEST.txt")
lines = [f"ZIP_MANIFEST for {NAME}", f"files: {len(files)}", ""]
for p in files:
    lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.stat().st_size:>9}  {p.relative_to(ROOT)}")
(ROOT / "ZIP_MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files + [ROOT / "ZIP_MANIFEST.txt"]:
        z.write(p, Path(NAME) / p.relative_to(ROOT))
print(out, round(out.stat().st_size / 1e6, 2), "MB;", len(files) + 1, "files")
