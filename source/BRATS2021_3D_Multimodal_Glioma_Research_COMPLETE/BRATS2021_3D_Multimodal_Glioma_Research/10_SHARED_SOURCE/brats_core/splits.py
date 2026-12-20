"""Locked patient-wise split utilities. E0 recipe is copied verbatim from the E0 notebook (cell 12)."""
import hashlib
from pathlib import Path
import pandas as pd
from .constants import SPLIT_SHA256, SPLIT_COUNTS, N_PATIENTS, SPLIT_SEED, SPLIT_COLUMNS


class SplitError(RuntimeError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_split_file(path, expected_sha=SPLIT_SHA256):
    """Return the split DataFrame if (and only if) the file is the locked E0 split. Otherwise raise SplitError."""
    path = Path(path)
    if not path.exists():
        raise SplitError(f"split.csv not found: {path}. Run notebook 01 (E0 recovery) first. Do NOT create a new split.")
    got = sha256_file(path)
    if got != expected_sha:
        raise SplitError(f"split.csv SHA256 mismatch.\n expected {expected_sha}\n got      {got}\nStop and investigate (do not continue).")
    df = pd.read_csv(path)
    validate_split_df(df)
    return df


def validate_split_df(df):
    miss = set(SPLIT_COLUMNS) - set(df.columns)
    if miss:
        raise SplitError(f"split.csv missing columns {sorted(miss)}")
    if len(df) != N_PATIENTS or not df.case_id.is_unique:
        raise SplitError("split.csv must have 1251 unique case_id")
    counts = df.split.value_counts().to_dict()
    if counts != SPLIT_COUNTS:
        raise SplitError(f"split counts {counts} != {SPLIT_COUNTS}")
    assert_no_overlap(df)
    return True


def assert_no_overlap(df):
    sets = {n: set(df.loc[df.split == n, "case_id"]) for n in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = sets[a] & sets[b]
        if inter:
            raise SplitError(f"patient overlap between {a} and {b}: {sorted(inter)[:5]}")


def ids_of(df, name):
    return sorted(df.loc[df.split == name, "case_id"].tolist())


def assert_ids_in_split(ids, df, allowed=("train",)):
    """Leakage guard: every id must belong to one of the allowed splits."""
    lut = df.set_index("case_id")["split"].to_dict()
    bad = [i for i in ids if lut.get(i) not in allowed]
    if bad:
        raise SplitError(f"LEAKAGE GUARD: {len(bad)} ids not in {allowed}: {[(b, lut.get(b)) for b in bad[:5]]}")
    return True


# ---- E0 recipe (verbatim logic) -------------------------------------------------------------
def _build_strata(data, n_wt=3):
    key = pd.Series("noET", index=data.index, dtype=object)
    has_et = data["has_et"] == 1
    if has_et.sum() > 0:
        wt_bins = pd.qcut(data.loc[has_et, "vox_wt"], q=n_wt, labels=False, duplicates="drop")
        key.loc[has_et] = "ET_WT" + wt_bins.astype(int).astype(str)
    return key


def _merge_rare(key, min_count):
    counts = key.value_counts()
    rare = counts[counts < min_count].index
    return key.where(~key.isin(rare), "RARE")


def make_patient_split(data, seed=SPLIT_SEED, n_val=125, n_test=126):
    from sklearn.model_selection import StratifiedShuffleSplit
    n_hold = n_val + n_test
    s1 = _merge_rare(_build_strata(data), 20)
    train_idx, hold_idx = next(StratifiedShuffleSplit(n_splits=1, test_size=n_hold, random_state=seed).split(data, s1))
    hold = data.iloc[hold_idx]
    s2 = _merge_rare(_build_strata(hold), 6)
    v_rel, t_rel = next(StratifiedShuffleSplit(n_splits=1, test_size=n_test, random_state=seed).split(hold, s2))
    split = pd.Series("", index=data.index, dtype=object)
    split.iloc[train_idx] = "train"
    split.iloc[hold_idx[v_rel]] = "val"
    split.iloc[hold_idx[t_rel]] = "test"
    return split


def rebuild_split_from_manifest(manifest_nosplit_csv, out_csv):
    """Recreate split.csv from data_manifest_nosplit.csv with the original E0 recipe and compare SHA256.
    Writes out_csv, returns (sha, matches_locked)."""
    m = pd.read_csv(manifest_nosplit_csv)
    need = {"case_id", "has_et", "vox_et", "vox_wt"}
    if need - set(m.columns) or len(m) != N_PATIENTS:
        raise SplitError("manifest_nosplit is incomplete")
    m = m.drop(columns=[c for c in ("split", "strat_key") if c in m.columns])
    m["split"] = make_patient_split(m)
    m[SPLIT_COLUMNS].to_csv(out_csv, index=False)
    sha = sha256_file(out_csv)
    return sha, sha == SPLIT_SHA256


def to_nnunet_splits(df):
    """nnU-Net v2 `splits_final.json` with ONE fold = the locked train/val split (Test is never listed).  Case identifiers use the BraTS ids."""
    return [{"train": ids_of(df, "train"), "val": ids_of(df, "val")}]
