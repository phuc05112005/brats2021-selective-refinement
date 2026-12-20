"""Synthetic geometry round-trip tests: preprocess_case (E1 logic) followed by restore_volume must reproduce the ORIGINAL mask exactly."""
import numpy as np, pytest
nib = pytest.importorskip("nibabel")
from brats_core import spatial
from brats_core.constants import MODALITIES

AXCODES = ["LPS", "RAS", "RPI", "ASL", "PIR", "SAR", "LAS", "RPS", "IAL"]


def make_affine(code, spacing=(1.0, 1.0, 1.0), rot_deg=0.0, shift=(10, -20, 30)):
    A = nib.orientations.axcodes2ornt(tuple(code))
    aff = nib.orientations.inv_ornt_aff(A, (7, 8, 9)) if False else None
    # build orientation matrix from axis codes: RAS-world unit vectors for each voxel axis
    mat = np.zeros((3, 3))
    names = {"R": (0, 1), "L": (0, -1), "A": (1, 1), "P": (1, -1), "S": (2, 1), "I": (2, -1)}
    for ax, ch in enumerate(code):
        w, s = names[ch]; mat[w, ax] = s
    mat = mat * np.array(spacing)[None, :]
    if rot_deg:
        t = np.deg2rad(rot_deg); R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]); mat = R @ mat
    out = np.eye(4); out[:3, :3] = mat; out[:3, 3] = shift
    return out


def make_case(code, shape=(30, 36, 24), seed=0, rot=0.0):
    rng = np.random.default_rng(seed)
    aff = make_affine(code, rot_deg=rot)
    seg = np.zeros(shape, np.uint8)
    seg[8:14, 10:20, 6:12] = 2; seg[10:13, 12:16, 8:10] = 1; seg[11:12, 13:15, 8:9] = 4
    brain = np.zeros(shape, np.float32); brain[4:-4, 5:-5, 3:-3] = 1
    nii = {m: nib.Nifti1Image((rng.normal(100, 20, shape) * brain).astype(np.float32), aff) for m in MODALITIES}
    nii["seg"] = nib.Nifti1Image(seg, aff)
    return nii, seg, aff


@pytest.mark.parametrize("code", AXCODES)
def test_roundtrip_exact(code):
    nii, seg, aff = make_case(code)
    image, seg_c, fg, meta = spatial.preprocess_case(nii)
    assert image.shape[0] == 4 and image.shape[1:] == seg_c.shape == tuple(meta["crop_shape"])
    assert set(np.unique(seg_c)) <= {0, 1, 2, 3}
    native, native_aff = spatial.restore_volume(seg_c, meta, native_labels=True)
    assert native.shape == seg.shape
    assert np.array_equal(native, seg), f"round-trip mismatch for {code}"
    assert np.allclose(native_aff, aff)


def test_roundtrip_oblique_affine():
    nii, seg, aff = make_case("LPS", rot=12.0)
    _, seg_c, _, meta = spatial.preprocess_case(nii)
    native, native_aff = spatial.restore_volume(seg_c, meta, native_labels=True)
    assert np.array_equal(native, seg) and np.allclose(native_aff, aff)


def test_roundtrip_float_map_and_nifti_io(tmp_path):
    nii, seg, aff = make_case("LPS")
    _, seg_c, _, meta = spatial.preprocess_case(nii)
    fmap = seg_c.astype(np.float32) * 0.25
    native, na = spatial.restore_volume(fmap, meta, native_labels=False, fill=0.0)
    ref, _ = spatial.restore_volume(seg_c, meta, native_labels=False)
    assert np.allclose(native, ref * 0.25)
    p = tmp_path / "pred.nii.gz"; lab, _ = spatial.restore_volume(seg_c, meta, native_labels=True)
    spatial.save_nifti(lab, na, p); back = nib.load(str(p))
    assert np.array_equal(np.asarray(back.dataobj), seg) and np.allclose(back.affine, aff)


def test_shape_guard():
    nii, _, _ = make_case("LPS"); _, seg_c, _, meta = spatial.preprocess_case(nii)
    with pytest.raises(ValueError):
        spatial.restore_volume(seg_c[:-1], meta, native_labels=True)


def test_zscore_foreground_stats():
    nii, _, _ = make_case("RAS"); image, _, fg, meta = spatial.preprocess_case(nii)
    for c in range(4):
        v = image[c][fg > 0]; v = v[v != 0]
        assert abs(v.mean()) < 1e-3 and abs(v.std() - 1) < 1e-3
    assert image.dtype == np.float32
    img16 = spatial.preprocess_case(nii, image_dtype=np.float16)[0]
    assert np.abs(img16.astype(np.float32) - image).max() < 5e-3


def test_bad_inputs_rejected():
    nii, _, _ = make_case("RAS")
    bad = dict(nii); bad["seg"] = nib.Nifti1Image(np.full(nii["seg"].shape, 3, np.uint8), nii["seg"].affine)
    with pytest.raises(ValueError):
        spatial.preprocess_case(bad)           # label 3 is not a valid BraTS native label
