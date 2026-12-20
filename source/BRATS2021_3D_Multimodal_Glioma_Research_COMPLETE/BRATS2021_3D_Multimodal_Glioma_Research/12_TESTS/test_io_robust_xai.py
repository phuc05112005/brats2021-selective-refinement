import io, tarfile, numpy as np, pandas as pd, pytest, torch
nib = pytest.importorskip("nibabel")
from brats_core import tar_io, robustness as RB, xai, profiling, external, components as C
from brats_core.constants import MODALITIES
import gzip


def _nii_bytes(arr, aff=None):
    img = nib.Nifti1Image(arr, np.eye(4) if aff is None else aff); b = img.to_bytes(); return gzip.compress(b)


def make_tar(path, n=3, extra=True, drop=None):
    rng = np.random.default_rng(0)
    with tarfile.open(path, "w") as t:
        for i in range(n):
            pid = f"BraTS2021_{i:05d}"
            for comp in MODALITIES + ["seg"]:
                if drop == (pid, comp):
                    continue
                arr = rng.normal(100, 10, (12, 12, 10)).astype(np.float32)
                if comp == "seg":
                    arr = np.zeros((12, 12, 10), np.uint8); arr[3:6, 3:6, 3:6] = 2; arr[4:5, 4:5, 4:5] = 4 if i != 1 else 1
                data = _nii_bytes(arr); ti = tarfile.TarInfo(f"BraTS2021_Training_Data/{pid}/{pid}_{comp}.nii.gz"); ti.size = len(data); t.addfile(ti, io.BytesIO(data))
        if extra:
            ti = tarfile.TarInfo("BraTS2021_Training_Data/.DS_Store"); ti.size = 3; t.addfile(ti, io.BytesIO(b"abc"))


def test_tar_index_audit_hash(tmp_path):
    p = tmp_path / "t.tar"; make_tar(p)
    idx, other = tar_io.build_tar_index(p)
    assert len(idx) == 15 and other == ["BraTS2021_Training_Data/.DS_Store"]
    rep = tar_io.check_index(idx, expected_patients=3); assert rep["pass"] and rep["complete"] == 3
    lk = tar_io.lookup_from_index(idx); ids = sorted(idx.patient_id.unique())
    with tarfile.open(p) as t:
        man, issues = tar_io.label_audit(t, lk, ids, progress=0)
        hashes = tar_io.content_hashes(t, lk, ids[:2], progress=0)
    assert len(man) == 3 and issues.empty and man.set_index("case_id").loc["BraTS2021_00000", "has_et"] == 1 and man.set_index("case_id").loc["BraTS2021_00001", "has_et"] == 0
    assert (man.vox_et <= man.vox_tc).all() and (man.vox_tc <= man.vox_wt).all()
    assert tar_io.duplicate_report(hashes).empty and len(hashes) == 10


def test_incomplete_patient_detected(tmp_path):
    p = tmp_path / "t.tar"; make_tar(p, drop=("BraTS2021_00001", "flair"))
    idx, _ = tar_io.build_tar_index(p); rep = tar_io.check_index(idx, 3)
    assert not rep["pass"] and rep["incomplete_or_duplicate"] == ["BraTS2021_00001"]


def test_content_hash_ignores_gzip_header_and_detects_duplicates(tmp_path):
    arr = np.random.default_rng(1).normal(size=(8, 8, 8)).astype(np.float32); p = tmp_path / "d.tar"
    with tarfile.open(p, "w") as t:
        for pid, mt in (("BraTS2021_00000", 1), ("BraTS2021_00001", 999)):
            for comp in MODALITIES + ["seg"]:
                a = arr if comp == "t1ce" else (np.zeros((8, 8, 8), np.uint8) + (comp == "seg"))
                raw = nib.Nifti1Image(a, np.eye(4)).to_bytes(); buf = io.BytesIO()
                with gzip.GzipFile(fileobj=buf, mode="wb", mtime=mt) as g:      # different gzip mtime -> different .gz bytes, same voxels
                    g.write(raw)
                d = buf.getvalue(); ti = tarfile.TarInfo(f"x/{pid}/{pid}_{comp}.nii.gz"); ti.size = len(d); t.addfile(ti, io.BytesIO(d))
    idx, _ = tar_io.build_tar_index(p); lk = tar_io.lookup_from_index(idx)
    with tarfile.open(p) as t:
        h = tar_io.content_hashes(t, lk, ["BraTS2021_00000", "BraTS2021_00001"], components=["t1ce"], progress=0)
    assert len(tar_io.duplicate_report(h)) == 1


@pytest.mark.parametrize("name", list(RB.STRESS))
def test_stress_transforms_keep_shape_and_background(name):
    rng = np.random.default_rng(0); fg = np.zeros((24, 24, 24), np.uint8); fg[4:20, 4:20, 4:20] = 1
    img = (rng.normal(0, 1, (4, 24, 24, 24)) * fg).astype(np.float32)
    out = RB.apply_stress(name, img, fg, seed=1)
    assert out.shape == img.shape and out.dtype == img.dtype and np.isfinite(out).all() and (out[:, fg == 0] == 0).all()
    assert not np.array_equal(out, img)
    if name.startswith("missing"):
        assert np.abs(out).sum(axis=(1, 2, 3)).tolist().count(0.0) == 1


def test_stress_deterministic_and_noise_level():
    img = np.zeros((4, 32, 32, 32), np.float32); fg = np.ones((32, 32, 32), np.uint8)
    a, b = RB.gaussian_noise(img, fg, 0.2, seed=3), RB.gaussian_noise(img, fg, 0.2, seed=3)
    assert np.array_equal(a, b) and abs(a.std() - 0.2) < 0.01


def test_integrated_gradients_completeness_on_smooth_model():
    """Correctness test of the IG implementation on a norm-free smooth model, where completeness must hold (float64)."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv3d(4, 8, 3, padding=1), torch.nn.Tanh(), torch.nn.Conv3d(8, 4, 1)).double(); x = torch.randn(1, 4, 8, 8, 8).double()
    attr, gap = xai.integrated_gradients(net, x, "WT", steps=64)
    assert attr.shape == x.shape and gap < 1e-2, gap
    roi = torch.zeros(1, 8, 8, 8).double(); roi[:, 2:6, 2:6, 2:6] = 1
    attr2, gap2 = xai.integrated_gradients(net, x, "ET", roi=roi, steps=64); assert gap2 < 1e-2


def test_ig_gradcam_occlusion_on_unet_run_and_have_right_shapes():
    torch.manual_seed(0); m = C.UNet3D(base=4, depth=2); x = torch.randn(1, 4, 16, 16, 16)
    attr, gap = xai.integrated_gradients(m, x, "WT", steps=8)       # NOTE: for InstanceNorm U-Nets the completeness gap can be large; notebooks REPORT it
    assert attr.shape == x.shape and np.isfinite(gap)
    cam = xai.gradcam3d(m, x, m.bott, "ET"); assert cam.shape == (1, 1, 16, 16, 16) and cam.min() >= 0 and cam.max() <= 1 + 1e-6
    occ, base = xai.occlusion_sensitivity(m, x, "WT", block=8, stride=8); assert occ.shape == (2, 2, 2) and np.isfinite(occ).all()


def test_profiling():
    m = C.UNet3D(base=4, depth=2); f = profiling.count_flops(m, (16, 16, 16)); assert f > 1e6
    f2 = profiling.count_flops(m, (32, 32, 32)); assert 6 < f2 / f < 10                  # ~8x voxels
    assert profiling.n_patches_sliding((240, 240, 155), (96, 96, 96)) > profiling.n_patches_sliding((100, 100, 100), (96, 96, 96))
    t = profiling.time_fn(lambda: m(torch.zeros(1, 4, 16, 16, 16)), n=3, warmup=1); assert t["median_s"] > 0 and t["n"] == 3


def test_external_manifest_and_labels(tmp_path):
    for cid, miss in (("A1", None), ("A2", "flair")):
        d = tmp_path / cid; d.mkdir()
        for s in ("t1n", "t1c", "t2w", "t2f", "seg"):
            if s == "t2f" and miss == "flair":
                continue
            nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), np.eye(4)), str(d / f"{cid}-{s}.nii.gz"))
    df = external.build_external_manifest(tmp_path, "brats2023_like")
    assert df.set_index("case_id").complete.to_dict() == {"A1": True, "A2": False}
    seg = np.array([0, 1, 2, 3]); assert external.map_external_labels(seg, "et_is_3").tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        external.map_external_labels(np.array([0, 4]), "et_is_3")           # never guess a mapping
    kept, dup = external.exclude_overlap_with_brats(df, {"A1": "h1", "A2": "h2"}, ["h1"]); assert dup == ["A1"] and kept.case_id.tolist() == ["A2"]


def test_count_flops_restores_device_and_mode():
    m = C.UNet3D(base=4, depth=2).train(); profiling.count_flops(m, (16, 16, 16))
    assert m.training and next(m.parameters()).device.type == "cpu"
