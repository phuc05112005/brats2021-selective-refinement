"""Reading BraTS 2021 directly from the TAR (no extraction), index building, label audit and content hashing."""
import gzip, hashlib, json, re
import numpy as np
import pandas as pd
from .constants import COMPONENTS, N_PATIENTS

_PAT = re.compile(r"(BraTS2021_\d+)_(t1ce|t1|t2|flair|seg)\.nii\.gz$")


def build_tar_index(tar_path):
    """Scan the TAR once. Returns DataFrame[patient_id, modality, tar_path, size_bytes, offset_data]; non-matching members are returned separately."""
    import tarfile
    rows, other = [], []
    with tarfile.open(tar_path, mode="r:") as tar:
        for mem in tar:
            if not mem.isfile():
                continue
            m = _PAT.search(mem.name)
            if m:
                rows.append({"patient_id": m.group(1), "modality": m.group(2), "tar_path": mem.name, "size_bytes": mem.size, "offset_data": mem.offset_data})
            else:
                other.append(mem.name)
    return pd.DataFrame(rows), other


def check_index(index_df, expected_patients=N_PATIENTS):
    cnt = index_df.groupby(["patient_id", "modality"]).size().unstack(fill_value=0)
    for c in COMPONENTS:
        if c not in cnt:
            cnt[c] = 0
    ok = (cnt[COMPONENTS] == 1).all(axis=1)
    return {"patients": int(len(cnt)), "complete": int(ok.sum()), "incomplete_or_duplicate": cnt.index[~ok].tolist(),
            "files": int(len(index_df)), "expected_patients": expected_patients, "pass": bool(len(cnt) == expected_patients and ok.all())}


def read_nifti_from_tar(tar, member_path):
    import nibabel as nib
    f = tar.extractfile(member_path)
    if f is None:
        raise FileNotFoundError(member_path)
    return nib.Nifti1Image.from_bytes(gzip.decompress(f.read()))


def lookup_from_index(index_df):
    d = index_df.copy(); d["modality"] = d["modality"].astype(str).str.lower().str.strip(); d["patient_id"] = d["patient_id"].astype(str).str.strip()
    return d.set_index(["patient_id", "modality"])["tar_path"].to_dict()


def label_audit(tar, lookup, case_ids, valid=(0, 1, 2, 4), progress=100):
    """Same logic/columns as the E0 notebook (cell 10): per-case voxel counts of NCR/ED/ET, TC, WT and has_et."""
    rows, issues = [], []
    for i, cid in enumerate(case_ids, 1):
        try:
            seg = np.asarray(read_nifti_from_tar(tar, lookup[(cid, "seg")]).dataobj)
            u = sorted(int(x) for x in np.unique(seg))
            bad = sorted(set(u) - set(valid))
            if bad:
                raise ValueError(f"invalid labels {bad}")
            n1, n2, n4 = int((seg == 1).sum()), int((seg == 2).sum()), int((seg == 4).sum())
            rows.append({"case_id": cid, "shape": str(tuple(seg.shape)), "vox_ncr": n1, "vox_ed": n2, "vox_et": n4, "vox_tc": n1 + n4,
                         "vox_wt": n1 + n2 + n4, "has_et": int(n4 > 0), "labels_found": json.dumps(u)})
        except Exception as e:
            issues.append({"patient_id": cid, "issue": repr(e)})
        if progress and (i % progress == 0 or i == len(case_ids)):
            print(f"label audit {i}/{len(case_ids)}")
    return pd.DataFrame(rows), pd.DataFrame(issues, columns=["patient_id", "issue"])


def content_hashes(tar, lookup, case_ids, components=COMPONENTS, progress=50):
    """sha256 of the DECOMPRESSED voxel bytes (+shape/dtype) for every component. Unlike hashing the .gz bytes this is independent of gzip headers,
    so identical images stored with different gzip metadata are detected. Returns long DataFrame."""
    rows = []
    for i, cid in enumerate(case_ids, 1):
        for c in components:
            a = np.ascontiguousarray(np.asarray(read_nifti_from_tar(tar, lookup[(cid, c)]).dataobj))
            h = hashlib.sha256(a.tobytes()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode())
            rows.append({"patient_id": cid, "component": c, "sha256": h.hexdigest()})
        if progress and (i % progress == 0 or i == len(case_ids)):
            print(f"content hash {i}/{len(case_ids)}")
    return pd.DataFrame(rows)


def duplicate_report(hash_df):
    d = hash_df.groupby(["component", "sha256"]).patient_id.apply(list).reset_index()
    return d[d.patient_id.apply(len) > 1]
