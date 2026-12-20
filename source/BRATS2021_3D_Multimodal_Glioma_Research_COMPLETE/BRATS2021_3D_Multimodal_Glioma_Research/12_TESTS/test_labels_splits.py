import numpy as np, pandas as pd, pytest
from conftest import synthetic_manifest
from brats_core import labels, splits
from brats_core.constants import SPLIT_SHA256, HD95_PENALTY_MM


def test_label_mapping_roundtrip():
    seg = np.array([0, 1, 2, 4, 0, 4])
    c = labels.native_to_contiguous(seg)
    assert c.tolist() == [0, 1, 2, 3, 0, 3]
    assert labels.contiguous_to_native(c).tolist() == seg.tolist()


def test_bad_labels_rejected():
    with pytest.raises(ValueError):
        labels.native_to_contiguous(np.array([0, 3]))
    with pytest.raises(ValueError):
        labels.contiguous_to_native(np.array([0, 4]))


def test_regions_nested():
    seg = np.random.default_rng(0).integers(0, 4, (10, 10, 10))
    r = labels.region_masks(seg)
    assert (r["ET"] <= r["TC"]).all() and (r["TC"] <= r["WT"]).all()
    assert r["ET"].sum() == (seg == 3).sum() and r["TC"].sum() == ((seg == 1) | (seg == 3)).sum()


def test_region_probs_numpy_and_torch():
    import torch
    p = np.random.default_rng(0).random((2, 4, 3, 3, 3)).astype(np.float32); p /= p.sum(1, keepdims=True)
    a = labels.region_probs(p); b = labels.region_probs(torch.from_numpy(p)).numpy()
    assert np.allclose(a, b, atol=1e-6) and np.allclose(a[:, 2], 1 - p[:, 0], atol=1e-6)


def test_locked_sha_has_64_hex_chars():
    assert len(SPLIT_SHA256) == 64 and int(SPLIT_SHA256, 16) > 0


def test_split_counts_deterministic_no_overlap(tmp_path):
    m = synthetic_manifest()
    s1 = splits.make_patient_split(m); s2 = splits.make_patient_split(m)
    assert (s1 == s2).all()
    assert s1.value_counts().to_dict() == {"train": 1000, "val": 125, "test": 126}
    d = m.assign(split=s1); splits.assert_no_overlap(d)


def test_verify_split_file_rejects_wrong_hash_and_missing(tmp_path):
    m = synthetic_manifest(); m["split"] = splits.make_patient_split(m)
    p = tmp_path / "split.csv"; m[["case_id", "split", "has_et", "vox_et", "vox_wt"]].to_csv(p, index=False)
    with pytest.raises(splits.SplitError):
        splits.verify_split_file(p)                      # synthetic file can never match the locked hash
    sha = splits.sha256_file(p)
    assert splits.verify_split_file(p, expected_sha=sha) is not None
    with pytest.raises(splits.SplitError):
        splits.verify_split_file(tmp_path / "nope.csv")


def test_rebuild_split_reports_mismatch(tmp_path):
    m = synthetic_manifest(); mp = tmp_path / "nosplit.csv"; m.to_csv(mp, index=False)
    sha, ok = splits.rebuild_split_from_manifest(mp, tmp_path / "split.csv")
    assert len(sha) == 64 and ok is False                # synthetic data != real E0 data -> must report mismatch


def test_leakage_guard():
    m = synthetic_manifest(); m["split"] = splits.make_patient_split(m)
    tr, va = splits.ids_of(m, "train"), splits.ids_of(m, "val")
    assert splits.assert_ids_in_split(tr[:10], m, ("train",))
    with pytest.raises(splits.SplitError):
        splits.assert_ids_in_split(tr[:5] + va[:1], m, ("train",))
    m2 = m.copy(); m2.loc[m2.case_id == tr[0], "split"] = "val"
    with pytest.raises(splits.SplitError):
        splits.assert_no_overlap(pd.concat([m, m2.loc[m2.case_id == tr[0]]]))   # same patient listed in train AND val
