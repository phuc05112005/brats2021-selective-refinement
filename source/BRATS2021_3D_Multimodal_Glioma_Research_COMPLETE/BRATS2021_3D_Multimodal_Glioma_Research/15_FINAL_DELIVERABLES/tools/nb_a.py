from nbtools import *

COMMON_INPUT_SRC = "- **`brats-core-src`** (Kaggle Dataset do bạn tự tạo từ thư mục `10_SHARED_SOURCE/`, xem `KAGGLE_SETUP_GUIDE.md`): chứa package `brats_core`.\n"


# ======================================================================= 01  E0 recovery
def nb01():
    c = header(
        "BRATS_E0_Recovery_and_Validation — khôi phục và khóa patient split của E0",
        "Xác nhận `split.csv` thật (1.251 bệnh nhân, 1.000/125/126, seed 42) bằng **SHA256**; nếu chưa có thì tái tạo đúng quy trình E0 và so checksum. "
        "Đồng thời bổ sung các mục E0 còn thiếu theo thiết kế: ngưỡng Q1 của Train, băm nội dung ảnh (tùy chọn) và kiểm thử metric/nhãn bằng mask nhân tạo.",
        "- **Patient-wise split**: tất cả lát cắt/ảnh của một bệnh nhân nằm trong *đúng một* tập (Train/Val/Test). Nếu không, mô hình 'nhìn thấy' bệnh nhân khi huấn luyện rồi bị kiểm tra lại trên chính bệnh nhân đó (**data leakage**) và Dice sẽ cao giả tạo.\n"
        "- **SHA256**: dấu vân tay của file. Chỉ cần đổi 1 dòng, hash đổi hoàn toàn. Ta dùng nó để chứng minh `split.csv` hôm nay giống hệt `split.csv` đã khóa ở E0.\n"
        "- **Phân tầng (stratified)**: chia sao cho các tập có tỷ lệ ca *không có ET* và phân bố thể tích u (WT) tương tự nhau.\n"
        "- **Q1 của Train**: phân vị 25% thể tích ET/TC trên *chỉ tập Train*; dùng để định nghĩa 'ET nhỏ', 'TC nhỏ' khi phân tích lỗi (thiết kế yêu cầu cố định từ Train, không tính lại từ Test).",
        "- `BraTS2021_Training_Data.tar` (Kaggle Dataset `dschettler8845/brats-2021-task1`) — **chỉ bắt buộc nếu chưa có split.csv và chưa có manifest**.\n"
        "- Dataset chứa output E0 cũ (ví dụ `brats2021-research-manifests`): `brats2021_tar_index.csv`, và nếu còn: `split.csv`, `data_manifest.csv`, `data_manifest_nosplit.csv`.\n" + COMMON_INPUT_SRC,
        "`split.csv`, `data_manifest.csv`, `split_sha256.txt`, `train_volume_thresholds.json`, `brats2021_tar_index.csv`, `e0_recovery_report.json`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_E0_Recovery_and_Validation", "brats_e0_recovery")
    c.append(md("## 1. Tìm các file đầu vào\nKhông giả định file nào tồn tại. Ô nào in `None` nghĩa là chưa attach."))
    c.append(code(r'''
TAR = find_one("BraTS2021_Training_Data.tar", required=False)
SPLIT_IN = find_one("split.csv", roots=("/kaggle/input",), required=False)        # chỉ nhận split từ input, không nhận file vừa sinh ra trong working
NOSPLIT_IN = find_one("data_manifest_nosplit.csv", roots=("/kaggle/input",), required=False)
MANIFEST_IN = find_one("data_manifest.csv", roots=("/kaggle/input",), required=False)
INDEX_IN = find_one("brats2021_tar_index.csv", roots=("/kaggle/input",), required=False)
for k, v in dict(TAR=TAR, SPLIT_IN=SPLIT_IN, NOSPLIT_IN=NOSPLIT_IN, MANIFEST_IN=MANIFEST_IN, INDEX_IN=INDEX_IN).items():
    print(f"{k:12s}: {v}")
'''))
    c.append(md("## 2. Khôi phục / xác minh `split.csv`\n"
                "- **Nhánh A**: có `split.csv` → kiểm tra SHA256. Khác → **DỪNG** (không sửa, không tự chia lại).\n"
                "- **Nhánh B**: không có split nhưng có manifest (cột `case_id, has_et, vox_et, vox_wt`) → chạy lại *đúng công thức E0* (seed 42) và so SHA256.\n"
                "- **Nhánh C**: không có gì → đọc lại nhãn SEG của cả 1.251 ca từ TAR (E0 cell 10), rồi như nhánh B.\n\n"
                "Nếu hash không khớp, nguyên nhân thường là khác phiên bản `scikit-learn`/`pandas` hoặc manifest khác bản gốc. **Không dùng split không khớp**; ghi lại báo cáo và hỏi giảng viên/người hướng dẫn."))
    c.append(code(r'''
from brats_core import splits, tar_io
from brats_core.constants import SPLIT_SHA256
import pandas as pd

REPORT = {"locked_sha256": SPLIT_SHA256, "branch": None, "notes": [], "sklearn": ENV.get("sklearn"), "pandas": ENV.get("pandas")}
SPLIT_OUT = OUT / "split.csv"
manifest_nosplit = None

def stop(msg):
    REPORT["stop_reason"] = msg
    (OUT / "e0_recovery_report.json").write_text(json.dumps(REPORT, indent=2))
    CHECKS.add("split.csv khớp checksum đã khóa", SPLIT_SHA256[:16] + "…", "MISMATCH/MISSING", False)
    CHECKS.show()
    raise RuntimeError(msg)

if SPLIT_IN is not None:
    REPORT["branch"] = "A: split.csv có sẵn -> kiểm tra SHA256"
    try:
        splits.verify_split_file(SPLIT_IN)
    except splits.SplitError as e:
        stop("split.csv có sẵn nhưng KHÔNG khớp checksum E0. DỪNG. " + str(e))
    shutil.copy(SPLIT_IN, SPLIT_OUT)
else:
    src_manifest = NOSPLIT_IN or MANIFEST_IN
    if src_manifest is not None:
        REPORT["branch"] = f"B: tái tạo split từ {Path(src_manifest).name}"
        manifest_nosplit = pd.read_csv(src_manifest)
    else:
        REPORT["branch"] = "C: đọc lại toàn bộ nhãn SEG từ TAR rồi tái tạo split"
        if TAR is None:
            stop("Không có split.csv, không có manifest và không có TAR. Attach ít nhất một trong các nguồn này.")
        import tarfile
        if INDEX_IN is not None:
            idx = pd.read_csv(INDEX_IN)
        else:
            idx, other = tar_io.build_tar_index(TAR); REPORT["non_matching_tar_members"] = other[:20]
        rep = tar_io.check_index(idx); REPORT["index_check"] = {k: v for k, v in rep.items() if k != "incomplete_or_duplicate"}
        assert rep["pass"], f"index không đạt: {rep}"
        lookup = tar_io.lookup_from_index(idx); ids = sorted(idx.patient_id.unique())
        t0 = time.time()
        with tarfile.open(TAR, mode="r:") as tar:
            manifest_nosplit, issues = tar_io.label_audit(tar, lookup, ids)
        REPORT["label_audit_seconds"] = round(time.time() - t0, 1)
        assert issues.empty, f"có {len(issues)} ca lỗi nhãn"
        manifest_nosplit.to_csv(OUT / "data_manifest_nosplit.csv", index=False)
    sha, ok = splits.rebuild_split_from_manifest(
        (OUT / "data_manifest_nosplit.csv") if (OUT / "data_manifest_nosplit.csv").exists() else src_manifest, SPLIT_OUT)
    REPORT["rebuilt_sha256"] = sha
    if not ok:
        SPLIT_OUT.rename(OUT / "split_REBUILT_MISMATCH.csv")
        stop(f"Split tái tạo có SHA256 {sha} khác bản đã khóa {SPLIT_SHA256}. DỪNG: không dùng file này. Kiểm tra phiên bản sklearn/pandas và manifest nguồn.")

df_split = splits.verify_split_file(SPLIT_OUT)          # xác minh lần cuối file sẽ được dùng ở mọi notebook sau
(OUT / "split_sha256.txt").write_text(splits.sha256_file(SPLIT_OUT) + "\n")
print("Nhánh:", REPORT["branch"])
print(df_split.split.value_counts().to_string())
print("SHA256:", splits.sha256_file(SPLIT_OUT))
CHECKS.add("split.csv khớp SHA256 đã khóa", SPLIT_SHA256, splits.sha256_file(SPLIT_OUT), splits.sha256_file(SPLIT_OUT) == SPLIT_SHA256)
CHECKS.add("1.251 ca duy nhất, 1000/125/126", "1251; 1000/125/126", f"{len(df_split)}; {df_split.split.value_counts().to_dict()}", True)
splits.assert_no_overlap(df_split); CHECKS.add("không trùng bệnh nhân giữa các tập", "0 overlap", "0", True)
CHECKS.add("ET rỗng toàn bộ dataset", 33, int((df_split.has_et == 0).sum()), int((df_split.has_et == 0).sum()) == 33)
'''))
    c.append(md("## 3. Manifest đầy đủ và ngưỡng Q1 của Train\n"
                "Ngưỡng 'ET nhỏ' / 'TC nhỏ' phải xác định **từ Train** rồi giữ cố định. Ở đây Q1 của ET tính trên các ca Train *có* ET (giả định ghi ở `OPEN_QUESTIONS.md` Q5)."))
    c.append(code(r'''
manifest_full = None
if manifest_nosplit is not None:
    manifest_full = manifest_nosplit.drop(columns=[c for c in ("split",) if c in manifest_nosplit.columns]).merge(df_split[["case_id", "split"]], on="case_id")
elif MANIFEST_IN is not None:
    mf = pd.read_csv(MANIFEST_IN)
    manifest_full = mf.drop(columns=[c for c in ("split",) if c in mf.columns]).merge(df_split[["case_id", "split"]], on="case_id") if "vox_tc" in mf.columns else None
if manifest_full is not None:
    manifest_full.to_csv(OUT / "data_manifest.csv", index=False)

tr = df_split[df_split.split == "train"]
th = {"derived_from": "TRAIN only", "n_train": int(len(tr)), "et_q1": float(tr[tr.has_et == 1].vox_et.quantile(0.25)), "wt_q1": float(tr.vox_wt.quantile(0.25)), "tc_q1": None}
if manifest_full is not None and "vox_tc" in manifest_full:
    th["tc_q1"] = float(manifest_full[manifest_full.split == "train"].vox_tc.quantile(0.25))
else:
    REPORT["notes"].append("vox_tc không có (chỉ có split.csv): tc_q1=None. Attach data_manifest.csv rồi chạy lại để có ngưỡng TC.")
(OUT / "train_volume_thresholds.json").write_text(json.dumps(th, indent=2)); print(th)
summ = df_split.groupby("split").agg(patients=("case_id", "count"), et_empty=("has_et", lambda s: int((s == 0).sum())), median_et=("vox_et", "median"), median_wt=("vox_wt", "median"))
summ.to_csv(OUT / "split_summary.csv"); print(summ)
CHECKS.add("ngưỡng Q1 của Train đã lưu", "file tồn tại", (OUT / "train_volume_thresholds.json").exists(), True)
CHECKS.add("tc_q1 có giá trị (cần data_manifest.csv)", "not None", th["tc_q1"], th["tc_q1"] is not None, critical=False)
'''))
    c.append(md("## 4. TAR index (cần cho E1)\nCopy index cũ nếu có; nếu chưa có và có TAR thì quét TAR để tạo (chỉ một lần)."))
    c.append(code(r'''
IDX_OUT = OUT / "brats2021_tar_index.csv"
if INDEX_IN is not None:
    shutil.copy(INDEX_IN, IDX_OUT); idx_df = pd.read_csv(IDX_OUT)
elif TAR is not None:
    idx_df, other = tar_io.build_tar_index(TAR); idx_df.to_csv(IDX_OUT, index=False); REPORT["non_matching_tar_members"] = other[:20]
else:
    idx_df = None; print("Không có index và không có TAR: bỏ qua (E1 sẽ cần index).")
if idx_df is not None:
    rep = tar_io.check_index(idx_df); print({k: v for k, v in rep.items() if k != "incomplete_or_duplicate"})
    CHECKS.add("TAR index: 1251 bệnh nhân x 5 thành phần", "6255 file, 1251 complete", f"{rep['files']} file, {rep['complete']} complete", rep["pass"] and rep["files"] == 6255)
    REPORT["split_vs_index_same_ids"] = bool(set(idx_df.patient_id) == set(df_split.case_id))
    CHECKS.add("ID trong index = ID trong split", True, REPORT["split_vs_index_same_ids"], REPORT["split_vs_index_same_ids"])
else:
    CHECKS.add("TAR index có sẵn", "file", "None", False, critical=False)
'''))
    c.append(md("## 5. (Tùy chọn) Băm *nội dung* ảnh của cả 4 modality + SEG\n"
                "E0 cũ chỉ hash T1ce và SEG trên **byte của file .gz** (có thể khác nhau dù ảnh giống nhau do header gzip). Ở đây hash **voxel sau giải nén** cho cả 5 thành phần.\n\n"
                "Ô dưới luôn chạy thử 5 ca để **đo** thời gian, rồi in ước tính (số học, chưa phải cam kết) cho 1.251 ca. Đặt `RUN_CONTENT_HASH = True` nếu muốn chạy toàn bộ."))
    c.append(code(r'''
RUN_CONTENT_HASH = False
if TAR is not None and idx_df is not None:
    import tarfile
    lookup = tar_io.lookup_from_index(idx_df); ids = sorted(idx_df.patient_id.unique())
    with tarfile.open(TAR, mode="r:") as tar:
        t0 = time.time(); h5 = tar_io.content_hashes(tar, lookup, ids[:5], progress=0); per_case = (time.time() - t0) / 5
        print(f"Đo được {per_case:.1f}s/ca  ->  ước tính toàn bộ ≈ {per_case * len(ids) / 60:.0f} phút (ước tính tuyến tính)")
        REPORT["content_hash_measured_s_per_case"] = per_case
        if RUN_CONTENT_HASH:
            hdf = tar_io.content_hashes(tar, lookup, ids)
        else:
            hdf = h5
    hdf.to_csv(OUT / "content_hashes.csv", index=False)
    dup = tar_io.duplicate_report(hdf); dup.to_csv(OUT / "content_duplicates.csv", index=False)
    REPORT["content_hash_scope"] = f"{hdf.patient_id.nunique()} bệnh nhân x 5 thành phần (voxel sau giải nén)"
    CHECKS.add("không có ảnh trùng nội dung (trong phạm vi đã băm)", "0", len(dup), len(dup) == 0, critical=RUN_CONTENT_HASH)
    if not RUN_CONTENT_HASH:
        print("LƯU Ý: mới băm 5 ca. Chưa được tuyên bố đã kiểm tra trùng lặp toàn bộ dataset.")
else:
    print("Bỏ qua (cần TAR + index).")
'''))
    c.append(md("## 6. Kiểm thử nhãn, vùng ET/TC/WT và metric bằng mask nhân tạo (synthetic — *không phải kết quả nghiên cứu*)"))
    c.append(code(r'''
import numpy as np
from brats_core import labels, metrics
seg = np.array([0, 1, 2, 4]); cont = labels.native_to_contiguous(seg)
ok1 = cont.tolist() == [0, 1, 2, 3] and labels.contiguous_to_native(cont).tolist() == [0, 1, 2, 4]
CHECKS.add("ánh xạ nhãn 0/1/2/4 <-> 0/1/2/3 hai chiều", "đúng", ok1, ok1)
vol = np.zeros((40, 40, 40), np.uint8); vol[10:30, 10:30, 10:30] = 2; vol[14:26, 14:26, 14:26] = 1; vol[18:22, 18:22, 18:22] = 3
r = labels.region_masks(vol); ok2 = bool((r["ET"] <= r["TC"]).all() and (r["TC"] <= r["WT"]).all())
CHECKS.add("ET ⊂ TC ⊂ WT", True, ok2, ok2)
m0 = metrics.evaluate_case(vol, vol); ok3 = m0["mdice"] == 1.0 and m0["mhd95"] == 0
CHECKS.add("metric: dự đoán = GT -> Dice 1, HD95 0", "1.0; 0", f"{m0['mdice']}; {m0['mhd95']}", ok3)
sh = np.roll(vol, 3, axis=0); m1 = metrics.evaluate_case(sh, vol); ok4 = 2.0 < m1["hd95_WT"] < 4.0
CHECKS.add("metric: dịch 3 voxel -> HD95 ≈ 3 mm", "2-4", round(m1["hd95_WT"], 2), ok4)
g = vol.copy(); g[g == 3] = 1; e = metrics.evaluate_case(vol, g)
ok5 = e["dice_ET"] == 0.0 and e["penalized_ET"] and e["empty_gt_ET"]
CHECKS.add("quy ước ET rỗng (một bên rỗng): Dice 0, HD95 bị phạt", True, ok5, ok5)
'''))
    c.append(md("## 7. Lưu báo cáo, kiểm tra và đóng gói"))
    c.append(code(r'''
(OUT / "e0_recovery_report.json").write_text(json.dumps(REPORT, indent=2))
for need in ("split.csv", "split_sha256.txt", "train_volume_thresholds.json"):
    CHECKS.add(f"output {need}", "tồn tại", (OUT / need).exists(), (OUT / need).exists())
'''))
    c.append(code(FINAL))
    c += footer("1. Tải ZIP từ tab **Output** của notebook (hoặc commit bằng *Save Version → Save & Run All* để output được lưu lại).\n"
                "2. Tạo/cập nhật Kaggle Dataset **`brats2021-research-manifests`** (New Version) với các file: `split.csv`, `data_manifest.csv`, `brats2021_tar_index.csv`, `train_volume_thresholds.json`, `split_sha256.txt`.\n"
                "3. **Điều kiện để sang notebook 02:** tổng thể `PASS`, hash `split.csv` = `7c90939d…b75e`. Nếu FAIL ở hash → dừng và báo lại (xem `TROUBLESHOOTING.md`).\n"
                "4. Commit `split.csv` vào git/kho lưu trữ của bạn để không bao giờ mất nữa.")
    return c


# ======================================================================= 02  E1 pilot validation
def nb02():
    c = header(
        "BRATS_E1_Preprocessing_Pilot_Validation — kiểm chứng 20 ca pilot E1 đã chạy",
        "Kiểm tra lại **file thật** của pilot E1 (không tin vào log cũ): key NPZ, dtype/shape, Z-score, nhãn, metadata, khả năng **khôi phục về không gian gốc**, "
        "lượng u được giữ lại khi lấy patch (center-crop so với 50% tâm-u), tốc độ đọc NPZ, và các ca pilot thuộc tập nào của split.",
        "- **NPZ**: file nén của NumPy; E1 lưu `image` (4 kênh MRI), `seg`, `foreground`.\n"
        "- **Canonical RAS + crop**: ảnh được xoay trục về chuẩn RAS và cắt bớt nền. Muốn so với ground truth gốc/nộp kết quả thì phải **đảo ngược** đúng các bước đó (undo crop → undo orientation). Ta kiểm tra bằng *round-trip*: đảo ngược rồi tiền xử lý lại phải ra đúng bản pilot.\n"
        "- **Patch tâm-u**: u chiếm phần nhỏ thể tích. Nếu chỉ lấy patch giữa ảnh, nhiều ca mất phần lớn ET. Ta đo điều này để chọn chiến lược lấy mẫu.",
        COMMON_INPUT_SRC + "- Output của E1 pilot: thư mục chứa `cases/*.npz` và `metadata/*.json` (dataset bạn đã tạo từ `/kaggle/working/brats_e1_preprocessed`).\n- Dataset `brats2021-research-manifests` (có `split.csv` đã xác minh từ notebook 01).",
        "`e1_pilot_validation_report.json`, `pilot_case_table.csv`, `pilot_sampling_retention.csv`, hình overlay, `checks.json`, ZIP.")
    c += setup_cells("BRATS_E1_Preprocessing_Pilot_Validation", "brats_e1_pilot_validation")
    c.append(md("## 1. Tìm dữ liệu và xác minh split"))
    c.append(code(r'''
import numpy as np, pandas as pd
from brats_core import splits, data, spatial
from brats_core.constants import MODALITIES, SPLIT_SHA256
CASES = find_dir_containing("*.npz", "cases"); META = CASES.parent / "metadata"
SPLIT_CSV = find_one("split.csv", roots=("/kaggle/input",))
SPLIT_DF = splits.verify_split_file(SPLIT_CSV)                         # dừng nếu hash không khớp
files = sorted(CASES.glob("*.npz")); ids = [f.stem for f in files]
print("cases dir:", CASES, "| n =", len(files)); print("metadata dir:", META, "| n =", len(list(META.glob("*.json"))))
CHECKS.add("split.csv khớp SHA256", SPLIT_SHA256[:12] + "…", "ok", True)
CHECKS.add("có 20 NPZ pilot", 20, len(files), len(files) == 20, critical=False)
CHECKS.add("mỗi NPZ có metadata JSON", "đủ", sum((META / f"{i}.json").exists() for i in ids), all((META / f"{i}.json").exists() for i in ids))
'''))
    c.append(md("## 2. Kiểm tra từng file NPZ: key, dtype, shape, nhãn, Z-score"))
    c.append(code(r'''
rows = []
for f in files:
    pid = f.stem
    with np.load(f) as d:
        keys = sorted(d.files); x, y, fg = d["image"], d["seg"], d["foreground"]
    st = []
    for ch in range(4):
        v = x[ch].astype(np.float32)[(fg > 0) & (x[ch] != 0)]; st.append((float(v.mean()), float(v.std())))
    et, tc, wt = (y == 3), np.isin(y, [1, 3]), np.isin(y, [1, 2, 3])
    rows.append({"case_id": pid, "split": SPLIT_DF.set_index("case_id")["split"].get(pid, "NOT_IN_SPLIT"), "npz_keys": ",".join(keys), "image_shape": x.shape, "image_dtype": str(x.dtype),
                 "seg_dtype": str(y.dtype), "labels": sorted(np.unique(y).tolist()), "nested_ok": bool((~et | tc).all() and (~tc | wt).all()),
                 "max_abs_mean": max(abs(m) for m, s in st), "max_abs_std_minus1": max(abs(s - 1) for m, s in st), "et_vox": int(et.sum()), "tc_vox": int(tc.sum()), "wt_vox": int(wt.sum()),
                 "shape_match": x.shape[1:] == y.shape == fg.shape})
T = pd.DataFrame(rows); T.to_csv(OUT / "pilot_case_table.csv", index=False)
print(T[["case_id", "split", "image_shape", "image_dtype", "labels", "et_vox", "max_abs_mean", "max_abs_std_minus1"]].to_string(index=False))
CHECKS.add("key NPZ = image, seg, foreground", "đủ", T.npz_keys.unique().tolist(), set(T.npz_keys.unique()) == {"foreground,image,seg"})
CHECKS.add("nhãn ⊂ {0,1,2,3}", "đúng", "ok", all(set(l) <= {0, 1, 2, 3} for l in T.labels))
CHECKS.add("ET ⊂ TC ⊂ WT", "đúng", int(T.nested_ok.sum()), bool(T.nested_ok.all()))
CHECKS.add("Z-score: mean≈0, std≈1 (foreground)", "|mean|<1e-3, |std-1|<1e-3", f"{T.max_abs_mean.max():.1e}; {T.max_abs_std_minus1.max():.1e}", T.max_abs_mean.max() < 1e-3 and T.max_abs_std_minus1.max() < 1e-3)
CHECKS.add("image/seg/foreground cùng shape", "đúng", int(T.shape_match.sum()), bool(T.shape_match.all()))
'''))
    c.append(md("## 3. Pilot thuộc tập nào của split?\n"
                "Pilot E1 chọn 20 ca có ID nhỏ nhất, **không** dựa vào split. Việc *tiền xử lý* các ca đó không gây leakage (mỗi ca được xử lý độc lập). Nhưng **E2 chỉ được huấn luyện bằng các ca Train** — bảng dưới cho biết bao nhiêu ca pilot dùng được."))
    c.append(code(r'''
print(T.split.value_counts().to_string())
usable = T[T.split == "train"].case_id.tolist()
print(f"\nCa pilot thuộc Train (dùng được cho E2 overfit/pilot): {len(usable)} / {len(T)}")
print("Ca KHÔNG được dùng để train:", T[T.split != "train"].case_id.tolist())
(OUT / "pilot_ids_usable_for_training.json").write_text(json.dumps(usable))
CHECKS.add("mọi ID pilot tồn tại trong split", "0 NOT_IN_SPLIT", int((T.split == "NOT_IN_SPLIT").sum()), bool((T.split != "NOT_IN_SPLIT").all()))
CHECKS.add("số ca pilot thuộc Train (thông tin)", "≥8 để overfit-test 8 ca", len(usable), len(usable) >= 8, critical=False)
'''))
    c.append(md("## 4. Metadata đầy đủ để khôi phục không gian"))
    c.append(code(r'''
REQUIRED = ["canonical_affine", "canonical_shape_before_crop", "crop_start_xyz", "crop_end_xyz_exclusive", "crop_shape", "original_components", "normalization_stats",
            "label_mapping_original_to_contiguous", "canonical_orientation", "modalities_order"]
missing = {i: [k for k in REQUIRED if k not in spatial.load_meta(META / f"{i}.json")] for i in ids}
bad = {k: v for k, v in missing.items() if v}
print("Thiếu key:", bad or "không")
m0 = spatial.load_meta(META / f"{ids[0]}.json"); print("Ví dụ orientation gốc:", m0["original_components"]["seg"]["orientation"], "-> canonical:", m0["canonical_orientation"])
CHECKS.add("metadata đủ key khôi phục không gian", "0 thiếu", len(bad), not bad)
'''))
    c.append(md("## 5. Round-trip khôi phục không gian trên dữ liệu thật\n"
                "Với mỗi ca: (a) khôi phục `seg` và 4 kênh về **không gian gốc** bằng `restore_volume` (undo crop → undo canonical orientation); (b) kiểm tra shape = shape gốc trong metadata; "
                "(c) chạy lại `preprocess_case` trên dữ liệu đã khôi phục — phải ra **đúng** crop, nhãn và ảnh của pilot E1. Đây là bằng chứng hai chiều giữa E1 và hàm đảo ngược."))
    c.append(code(r'''
import nibabel as nib
res = []
for f in files:
    pid = f.stem; meta = spatial.load_meta(META / f"{pid}.json"); img, seg, fg = data.load_case(f)
    nat_seg, aff = spatial.restore_volume(seg, meta, native_labels=True)
    shape_ok = nat_seg.shape == tuple(meta["original_components"]["seg"]["shape"]) and set(np.unique(nat_seg)) <= {0, 1, 2, 4}
    nii = {m: nib.Nifti1Image(spatial.restore_volume(img[i], meta, fill=0.0)[0].astype(np.float32), np.array(meta["original_components"][m]["affine"])) for i, m in enumerate(MODALITIES)}
    nii["seg"] = nib.Nifti1Image(nat_seg.astype(np.uint8), aff)
    im2, seg2, fg2, meta2 = spatial.preprocess_case(nii)
    same_crop = meta2["crop_start_xyz"] == meta["crop_start_xyz"] and meta2["crop_end_xyz_exclusive"] == meta["crop_end_xyz_exclusive"]
    res.append({"case_id": pid, "native_shape_ok": shape_ok, "same_crop": same_crop, "seg_identical": bool(same_crop and np.array_equal(seg2, seg)),
                "image_max_abs_diff": float(np.abs(im2 - img).max()) if im2.shape == img.shape else float("inf")})
R = pd.DataFrame(res); R.to_csv(OUT / "pilot_roundtrip.csv", index=False); print(R.to_string(index=False))
CHECKS.add("khôi phục về shape gốc + nhãn {0,1,2,4}", "20/20", f"{int(R.native_shape_ok.sum())}/20", bool(R.native_shape_ok.all()))
CHECKS.add("round-trip: crop và seg trùng pilot E1", "20/20", f"{int(R.seg_identical.sum())}/20", bool(R.seg_identical.all()))
CHECKS.add("round-trip: ảnh trùng (|Δ|<1e-3)", "<1e-3", f"{R.image_max_abs_diff.max():.1e}", R.image_max_abs_diff.max() < 1e-3)
'''))
    c.append(md("## 6. Lưu float16 có an toàn không? Và NPZ đọc nhanh cỡ nào?\n"
                "Toàn bộ 1.251 ca ở float32 nén ≈ 16 GB, sát giới hạn 19.5 GB của `/kaggle/working`. Notebook E1-full dùng float16 (≈ một nửa). Ta **đo** sai số lượng tử hóa trên pilot thay vì giả định.\n"
                "Thời gian đọc một ca quyết định tốc độ huấn luyện (mỗi step phải đọc 1 volume)."))
    c.append(code(r'''
errs, times = [], []
for f in files:
    t = time.perf_counter(); img, seg, fg = data.load_case(f); times.append(time.perf_counter() - t)
    errs.append(float(np.abs(img.astype(np.float16).astype(np.float32) - img).max()))
print(f"sai số tuyệt đối tối đa khi lưu float16: {max(errs):.4f} (giá trị Z-score |z| tối đa ≈ {max(float(np.abs(data.load_case(f)[0]).max()) for f in files[:5]):.1f})")
print(f"thời gian đọc 1 NPZ: median {np.median(times):.2f}s, p90 {np.quantile(times, .9):.2f}s  (CPU của phiên này)")
REP = {"float16_max_abs_error": max(errs), "npz_load_median_s": float(np.median(times)), "npz_load_p90_s": float(np.quantile(times, .9))}
CHECKS.add("sai số float16 < 0.02 (z-score)", "<0.02", f"{max(errs):.4f}", max(errs) < 0.02)
'''))
    c.append(md("## 7. Center-crop hay 50% tâm-u? (lượng u được giữ lại)\n"
                "Với từng patch size 64/96/128 so sánh: (i) **center-crop** cố định; (ii) sampler thiết kế (50% tâm voxel u, 50% ngẫu nhiên trong não). "
                "Cột `*_retained` = tỷ lệ voxel ET/TC/WT của cả volume nằm trong patch."))
    c.append(code(r'''
N_SAMPLES = 40          # số patch lấy mẫu cho mỗi (ca, patch size); tăng lên 100+ nếu muốn ước lượng mượt hơn
rows = []
for f in files:
    img, seg, fg = data.load_case(f)
    for P in (64, 96, 128):
        patch = (P, P, P); start_c = [(s - P) // 2 for s in seg.shape]; tots = data._region_counts(seg); rc = data.patch_retention(seg, start_c, patch, tots)
        rng = np.random.default_rng(0); acc = {"ET": [], "TC": [], "WT": []}; tum = 0
        for _ in range(N_SAMPLES):
            _, ps, st, used = data.sample_patch(img, seg, fg, patch, rng); r = data.patch_retention(seg, st, patch, tots); tum += used
            for k in acc: acc[k].append(r[k])
        rows.append({"case_id": f.stem, "patch": P, **{f"center_{k}_retained": rc[k] for k in rc}, **{f"sampler_{k}_retained": float(np.nanmean(v)) for k, v in acc.items()}, "tumor_centered_frac": tum / N_SAMPLES})
S = pd.DataFrame(rows); S.to_csv(OUT / "pilot_sampling_retention.csv", index=False)
agg = S.groupby("patch")[[c for c in S.columns if "retained" in c] + ["tumor_centered_frac"]].mean().round(3); print(agg.to_string())
print("\nTỷ lệ ca mà center-crop giữ <50% ET của volume:", S.groupby("patch").center_ET_retained.apply(lambda v: round(float((v < 0.5).mean()), 2)).to_dict())
print("Tỷ lệ ca mà center-crop giữ 0 voxel ET           :", S.groupby("patch").center_ET_retained.apply(lambda v: round(float((v == 0).mean()), 2)).to_dict())
CHECKS.add("sampler: ~50% patch tâm-u", "0.4–0.6", float(S.tumor_centered_frac.mean().round(3)), 0.4 <= S.tumor_centered_frac.mean() <= 0.6)
CHECKS.add("sampler giữ nhiều ET hơn center-crop (patch 96)", "sampler ≥ center", f"{agg.loc[96, 'sampler_ET_retained']:.2f} vs {agg.loc[96, 'center_ET_retained']:.2f}", agg.loc[96, "sampler_ET_retained"] >= agg.loc[96, "center_ET_retained"])
'''))
    c.append(md("## 8. Hình minh họa (ảnh + nhãn)"))
    c.append(code(r'''
from brats_core.viz import plot_case_overlay
for f in files[:2]:
    img, seg, fg = data.load_case(f); plot_case_overlay(img, seg, path=OUT / f"overlay_{f.stem}.png", title=f.stem)
print(sorted(p.name for p in OUT.glob("overlay_*.png")))
REP.update({"n_cases": len(files), "pilot_split_counts": T.split.value_counts().to_dict()}); (OUT / "e1_pilot_validation_report.json").write_text(json.dumps(REP, indent=2))
'''))
    c.append(code(FINAL))
    c += footer("1. Tải ZIP. Đọc bảng mục 3: bao nhiêu ca pilot thuộc Train.\n"
                "2. **Điều kiện sang notebook 03 (E1 full):** tổng thể `PASS` và round-trip 20/20.\n"
                "3. Nếu float16 không đạt (mục 6) hoặc bạn muốn giữ float32: đặt `IMAGE_DTYPE = np.float32` ở notebook 03 và xử lý dung lượng theo từng tập (Train/Val/Test) thành các Kaggle Dataset riêng.")
    return c
