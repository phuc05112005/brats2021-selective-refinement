"""Preprocessing (mirrors E1) and exact inverse spatial transform (crop -> canonical RAS -> native orientation).

Array layout everywhere in this project: image (C,X,Y,Z), seg (X,Y,Z)  -- identical to the E1 NPZ files.
Axis permutation between NPZ and network input: IDENTITY (the E2 pilot transposed to ZYX; the new pipeline does not).
"""
import json
import numpy as np
from .constants import MODALITIES, LABEL_TO_CONTIGUOUS, CONTIGUOUS_TO_LABEL
from .labels import native_to_contiguous, contiguous_to_native

CROP_MARGIN = 8
MIN_STD = 1e-6


def _nib():
    import nibabel as nib
    return nib


def foreground_mask(arrays):
    masks = [np.isfinite(a) & (a != 0) for a in arrays.values()]
    fg = np.logical_or.reduce(masks)
    if not fg.any():
        raise ValueError("empty foreground")
    return fg


def bbox(mask, margin=CROP_MARGIN):
    starts, ends = [], []
    for ax, c in enumerate(np.where(mask)):
        starts.append(max(int(c.min()) - margin, 0))
        ends.append(min(int(c.max()) + 1 + margin, mask.shape[ax]))
    return tuple(starts), tuple(ends)


def crop(a, start, end):
    return a[tuple(slice(s, e) for s, e in zip(start, end))]


def zscore(a, fg, min_std=MIN_STD):
    valid = fg & np.isfinite(a) & (a != 0)
    if not valid.any():
        raise ValueError("no valid voxels for z-score")
    vals = a[valid].astype(np.float32)
    mean, std = float(vals.mean()), float(vals.std())
    if std < min_std:
        raise ValueError(f"std too small: {std}")
    out = np.zeros(a.shape, dtype=np.float32)
    out[valid] = (a[valid].astype(np.float32) - mean) / std
    return out, {"mean": mean, "std": std, "n_voxels": int(valid.sum())}


def orientation_codes(img):
    return tuple(_nib().aff2axcodes(img.affine))


def preprocess_case(nii, crop_margin=CROP_MARGIN, image_dtype=np.float32):
    """nii: dict name->nibabel image for t1,t1ce,t2,flair,seg (native orientation, as read from the TAR).
    Returns image(C,X,Y,Z), seg(X,Y,Z) uint8 contiguous, fg(X,Y,Z) uint8, meta(dict, JSON-serialisable)."""
    nib = _nib()
    original = {k: {"shape": list(v.shape), "affine": np.asarray(v.affine).tolist(),
                    "orientation": list(orientation_codes(v)),
                    "spacing_mm": [float(x) for x in v.header.get_zooms()[:3]]} for k, v in nii.items()}
    can = {k: nib.as_closest_canonical(v) for k, v in nii.items()}
    ref = can["t1"]
    for k, v in can.items():
        if v.shape != ref.shape:
            raise ValueError(f"{k}: shape mismatch after canonicalization")
        if not np.allclose(v.affine, ref.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{k}: affine mismatch; no automatic resampling")
    arrays = {k: np.asarray(can[k].dataobj, dtype=np.float32) for k in MODALITIES}
    seg_f = np.asarray(can["seg"].dataobj, dtype=np.float32)
    seg_i = np.rint(seg_f).astype(np.int16)
    if not np.allclose(seg_f, seg_i, atol=1e-4):
        raise ValueError("SEG is not integer valued")
    fg = foreground_mask(arrays)
    start, end = bbox(fg, crop_margin)
    fg_c = crop(fg, start, end)
    chans, stats = [], {}
    for m in MODALITIES:
        z, st = zscore(crop(arrays[m], start, end), fg_c)
        chans.append(z)
        stats[m] = st
    seg_c = native_to_contiguous(crop(seg_i, start, end)).astype(np.uint8)
    image = np.stack(chans, 0).astype(image_dtype)
    assert image.shape[1:] == seg_c.shape
    meta = {
        "patient_id": None,
        "modalities_order": list(MODALITIES),
        "array_layout": {"image": "CXYZ", "seg": "XYZ"},
        "axis_permutation_npz_to_network": [0, 1, 2],
        "canonical_orientation": list(orientation_codes(ref)),
        "canonical_shape_before_crop": list(ref.shape),
        "canonical_affine": np.asarray(ref.affine).tolist(),
        "canonical_spacing_mm": [float(x) for x in ref.header.get_zooms()[:3]],
        "crop_start_xyz": list(start), "crop_end_xyz_exclusive": list(end), "crop_shape": list(seg_c.shape),
        "crop_margin_voxels": crop_margin,
        "normalization": "per-modality Z-score on finite non-zero foreground",
        "normalization_stats": stats,
        "image_dtype": str(np.dtype(image_dtype)),
        "label_mapping_original_to_contiguous": {str(k): v for k, v in LABEL_TO_CONTIGUOUS.items()},
        "label_mapping_contiguous_to_original": {str(k): v for k, v in CONTIGUOUS_TO_LABEL.items()},
        "regions_contiguous": {"ET": [3], "TC": [1, 3], "WT": [1, 2, 3]},
        "resampling": "none",
        "original_components": original,
    }
    return image, seg_c, fg_c.astype(np.uint8), meta


def load_meta(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def restore_volume(arr_xyz, meta, native_labels=False, fill=0):
    """Undo crop, pad, canonical orientation. arr_xyz has the crop shape (X,Y,Z) (labels or float map).
    native_labels=True: arr is contiguous labels 0..3 and is mapped back to 0/1/2/4.
    Returns (array in native orientation/shape, native affine (4x4))."""
    nib = _nib()
    arr = np.asarray(arr_xyz)
    crop_shape = tuple(meta["crop_shape"])
    if arr.shape != crop_shape:
        raise ValueError(f"array shape {arr.shape} != crop_shape {crop_shape}")
    if native_labels:
        arr = contiguous_to_native(arr).astype(np.uint8)
    canon = np.full(tuple(meta["canonical_shape_before_crop"]), fill, dtype=arr.dtype)
    sl = tuple(slice(s, e) for s, e in zip(meta["crop_start_xyz"], meta["crop_end_xyz_exclusive"]))
    canon[sl] = arr
    ref_key = "seg" if "seg" in meta["original_components"] else "t1"
    orig_aff = np.asarray(meta["original_components"][ref_key]["affine"], dtype=np.float64)
    can_aff = np.asarray(meta["canonical_affine"], dtype=np.float64)
    o_can = nib.orientations.io_orientation(can_aff)
    o_orig = nib.orientations.io_orientation(orig_aff)
    xfm = nib.orientations.ornt_transform(o_can, o_orig)
    native = nib.orientations.apply_orientation(canon, xfm)
    expect = tuple(meta["original_components"][ref_key]["shape"])
    if native.shape != expect:
        raise AssertionError(f"restored shape {native.shape} != original {expect}")
    return native, orig_aff


def save_nifti(arr, affine, path, dtype=np.uint8):
    nib = _nib()
    nib.save(nib.Nifti1Image(np.asarray(arr).astype(dtype), affine), str(path))


def native_to_crop(arr_native, meta, native_labels=True):
    """Forward transform of an array in the ORIGINAL (native) space to the E1 crop space (X,Y,Z): reorient to canonical RAS, crop,
    optionally map labels 0/1/2/4 -> 0/1/2/3. Used to evaluate predictions produced by external pipelines (nnU-Net, MedNeXt) in the same space as NPZ."""
    nib = _nib()
    ref_key = "seg" if "seg" in meta["original_components"] else "t1"
    orig_aff = np.asarray(meta["original_components"][ref_key]["affine"], dtype=np.float64)
    can_aff = np.asarray(meta["canonical_affine"], dtype=np.float64)
    xfm = nib.orientations.ornt_transform(nib.orientations.io_orientation(orig_aff), nib.orientations.io_orientation(can_aff))
    canon = nib.orientations.apply_orientation(np.asarray(arr_native), xfm)
    if tuple(canon.shape) != tuple(meta["canonical_shape_before_crop"]):
        raise ValueError(f"canonical shape {canon.shape} != {meta['canonical_shape_before_crop']}")
    sl = tuple(slice(s0, e) for s0, e in zip(meta["crop_start_xyz"], meta["crop_end_xyz_exclusive"]))
    out = canon[sl]
    return native_to_contiguous(out).astype(np.uint8) if native_labels else out
