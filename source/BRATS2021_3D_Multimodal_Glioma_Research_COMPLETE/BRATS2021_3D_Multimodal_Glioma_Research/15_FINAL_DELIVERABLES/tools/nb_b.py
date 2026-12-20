from nbtools import *
from nb_a import COMMON_INPUT_SRC


# ======================================================================= 03  E1 full preprocessing
def nb03():
    c = header(
        "BRATS_E1_Full_Preprocessing — tiền xử lý toàn bộ 1.251 ca",
        "Chạy **đúng pipeline E1 đã kiểm chứng** (canonical RAS → crop vùng não + margin 8 → Z-score từng modality → map nhãn → lưu NPZ + metadata) cho **toàn bộ** Train/Val/Test, "
        "kèm manifest từng ca, đối chiếu thể tích u với `split.csv` (E0) và QC.",
        "- **Tiền xử lý độc lập từng ca** (không 'học' thống kê từ nhiều ca) nên xử lý cả Val/Test ở bước này **không** gây leakage; leakage chỉ xảy ra khi *huấn luyện/chọn mô hình* dùng Val/Test sai cách.\n"
        "- **Z-score**: trừ trung bình, chia độ lệch chuẩn trên vùng não (voxel ≠ 0) của *từng chuỗi MRI*, vì cường độ MRI không có đơn vị chuẩn.\n"
        "- **float16**: lưu cường độ bằng 16-bit để nửa dung lượng (≈8 GB thay vì ≈16 GB). Notebook 02 đã đo sai số trên pilot; ở đây đo lại.\n"
        "- **Đối chiếu chéo**: số voxel ET/TC/WT sau tiền xử lý phải *bằng đúng* số voxel trong `split.csv` (tính từ SEG gốc ở E0) vì crop không được cắt mất u.",
        COMMON_INPUT_SRC + "- `BraTS2021_Training_Data.tar` (`dschettler8845/brats-2021-task1`).\n- `brats2021-research-manifests` có `split.csv` (đã xác minh ở notebook 01) và `brats2021_tar_index.csv`.",
        "`cases/*.npz` (image, seg, foreground), `metadata/*.json`, `e1_full_manifest.csv`, `e1_config.json`, `e1_qc_report.json`, `checks.json`, ZIP.\n\n"
        "*Thời gian:* pilot E1 xử lý 20 ca trong ≈0.97 phút (≈2.9 s/ca) ⇒ ước tính ≈1 giờ cho 1.251 ca (ngoại suy tuyến tính, chưa đo).")
    c += setup_cells("BRATS_E1_Full_Preprocessing", "brats_e1_full")
    c.append(md("## 1. Đầu vào, cấu hình và kiểm tra dung lượng"))
    c.append(code(r'''
import numpy as np, pandas as pd, tarfile, gc, hashlib, shutil
from datetime import datetime, timezone
from brats_core import splits, tar_io, spatial
from brats_core.constants import SPLIT_SHA256, MODALITIES, COMPONENTS

SPLIT_CSV = find_one("split.csv", roots=("/kaggle/input",)); SPLIT_DF = splits.verify_split_file(SPLIT_CSV)
TAR = find_one("BraTS2021_Training_Data.tar"); INDEX_CSV = find_one("brats2021_tar_index.csv", roots=("/kaggle/input",))
IDX = pd.read_csv(INDEX_CSV); rep = tar_io.check_index(IDX); assert rep["pass"], rep
LOOKUP = tar_io.lookup_from_index(IDX)
assert set(IDX.patient_id) == set(SPLIT_DF.case_id), "ID index != ID split"

# ---------------- cấu hình (ghi vào e1_config.json) ----------------
IMAGE_DTYPE = np.float16          # np.float32 để giữ nguyên như pilot (≈16 GB, cần chia theo tập)
RUN_SPLITS = ["train", "val", "test"]
MAX_CASES = None                  # đặt số nhỏ (vd 10) để chạy thử trước khi chạy full
TIME_BUDGET_S = 10.5 * 3600       # dừng an toàn trước giới hạn 12h của Kaggle; chạy lại sẽ tiếp tục (bỏ qua ca đã xong)
CASES_DIR, META_DIR = OUT / "cases", OUT / "metadata"; CASES_DIR.mkdir(exist_ok=True); META_DIR.mkdir(exist_ok=True)

order = [i for s in RUN_SPLITS for i in splits.ids_of(SPLIT_DF, s)]
if MAX_CASES: order = order[:MAX_CASES]
est_gb = len(order) * (6.4e-3 if IMAGE_DTYPE == np.float16 else 12.8e-3)   # ước tính từ ≈12.8 MB/ca (pilot, float32) và ≈ một nửa cho float16
free_gb = shutil.disk_usage(OUT).free / 1024**3
print(f"{len(order)} ca | ước tính dung lượng ≈ {est_gb:.1f} GB (suy ra từ pilot, chưa đo float16) | trống {free_gb:.1f} GB")
CHECKS.add("đủ dung lượng (ước tính x1.3)", f"> {est_gb * 1.3:.1f} GB", f"{free_gb:.1f} GB", free_gb > est_gb * 1.3)
'''))
    c.append(md("## 2. Hàm xử lý một ca + QC ngay trong bộ nhớ\nDùng đúng `spatial.preprocess_case` (đã kiểm thử và khớp 20/20 với pilot E1)."))
    c.append(code(r'''
def process_one(tar, pid):
    t0 = time.time()
    nii = {k: tar_io.read_nifti_from_tar(tar, LOOKUP[(pid, k)]) for k in COMPONENTS}
    image, seg, fg, meta = spatial.preprocess_case(nii, image_dtype=IMAGE_DTYPE)
    img32 = image.astype(np.float32); zs = []
    for ch, m in enumerate(MODALITIES):
        # mean/std over ALL voxels used by the Z-score (n_voxels from the normalisation stats); voxels whose z is exactly 0 contribute nothing to the sums,
        # so they must not be dropped from the denominator (dropping them biased the std check on small / integer-valued volumes)
        v = img32[ch][(fg > 0) & (img32[ch] != 0)].astype(np.float64); nv = meta["normalization_stats"][m]["n_voxels"]
        zs.append((float(v.sum() / nv), float(np.sqrt((v ** 2).sum() / nv))))
    et, tc, wt = (seg == 3), np.isin(seg, [1, 3]), np.isin(seg, [1, 2, 3])
    assert np.all(~et | tc) and np.all(~tc | wt) and set(np.unique(seg).tolist()) <= {0, 1, 2, 3}
    meta.update(patient_id=pid, created_utc=datetime.now(timezone.utc).isoformat(), source_tar_member_paths={k: LOOKUP[(pid, k)] for k in COMPONENTS},
                split=SPLIT_DF.set_index("case_id").loc[pid, "split"])
    npz = CASES_DIR / f"{pid}.npz"; tmp = CASES_DIR / f"{pid}.tmp.npz"
    np.savez_compressed(tmp, image=image, seg=seg, foreground=fg); tmp.replace(npz)          # ghi nguyên tử: không để lại file dở dang
    (META_DIR / f"{pid}.json").write_text(json.dumps(meta, ensure_ascii=False))
    return {"case_id": pid, "split": meta["split"], "status": "success", "original_shape": str(tuple(meta["canonical_shape_before_crop"])), "crop_shape": str(tuple(seg.shape)),
            "et_vox": int(et.sum()), "tc_vox": int(tc.sum()), "wt_vox": int(wt.sum()), "npz_mb": round(npz.stat().st_size / 1024**2, 3),
            "max_abs_zmean": max(abs(m) for m, s in zs), "max_abs_zstd_err": max(abs(s - 1) for m, s in zs), "image_dtype": str(image.dtype), "seconds": round(time.time() - t0, 2),
            "npz_path": f"cases/{pid}.npz", "meta_path": f"metadata/{pid}.json", "error": ""}

def already_done(pid):
    p = CASES_DIR / f"{pid}.npz"; m = META_DIR / f"{pid}.json"
    if not (p.exists() and m.exists()): return False
    try:
        with np.load(p) as d: return set(d.files) == {"image", "seg", "foreground"}
    except Exception:
        return False
print("helpers ready")
'''))
    c.append(md("## 3. Chạy (có resume)\nCa đã có NPZ hợp lệ được bỏ qua. Manifest được ghi định kỳ nên nếu phiên bị ngắt vẫn giữ được tiến độ.\n\n"
                "**Gợi ý:** chạy thử `MAX_CASES = 10` trước để xem tốc độ thật, rồi đặt `MAX_CASES = None` và *Save & Run All*."))
    c.append(code(r'''
MAN_PATH = OUT / "e1_full_manifest.csv"
prev = pd.read_csv(MAN_PATH) if MAN_PATH.exists() else pd.DataFrame()
done_rows = {r["case_id"]: r for r in prev.to_dict("records") if r.get("status") == "success" and already_done(r["case_id"])}
rows = list(done_rows.values()); t_start = time.time(); stopped_early = False
with tarfile.open(TAR, mode="r:") as tar:
    for n, pid in enumerate(order, 1):
        if pid in done_rows: continue
        if time.time() - t_start > TIME_BUDGET_S:
            stopped_early = True; print("Hết ngân sách thời gian: dừng an toàn. Chạy lại notebook (với output này làm input) để tiếp tục."); break
        try:
            rows.append(process_one(tar, pid))
        except Exception as e:
            rows.append({"case_id": pid, "split": SPLIT_DF.set_index("case_id").loc[pid, "split"], "status": "failed", "error": repr(e)}); print("FAILED", pid, repr(e))
        if len(rows) % 25 == 0:
            pd.DataFrame(rows).to_csv(MAN_PATH, index=False); done = sum(r["status"] == "success" for r in rows)
            print(f"[{len(rows)}/{len(order)}] success={done} | {(time.time() - t_start) / max(len(rows) - len(done_rows), 1):.1f}s/ca"); gc.collect()
M = pd.DataFrame(rows); M.to_csv(MAN_PATH, index=False)
print(M.status.value_counts().to_string(), "| tổng thời gian phiên:", round((time.time() - t_start) / 60, 1), "phút")
'''))
    c.append(md("## 4. QC toàn bộ + đối chiếu với E0"))
    c.append(code(r'''
ok = M[M.status == "success"].merge(SPLIT_DF[["case_id", "vox_et", "vox_wt", "has_et"]], on="case_id")
n_total = len(order); n_ok = len(ok); n_fail = int((M.status == "failed").sum())
CHECKS.add("số ca thành công", n_total, n_ok, n_ok == n_total and not stopped_early)
CHECKS.add("số ca thất bại", 0, n_fail, n_fail == 0)
CHECKS.add("thể tích ET sau tiền xử lý = vox_et của E0 (mọi ca)", "0 sai khác", int((ok.et_vox != ok.vox_et).sum()), bool((ok.et_vox == ok.vox_et).all()))
CHECKS.add("thể tích WT sau tiền xử lý = vox_wt của E0 (mọi ca)", "0 sai khác", int((ok.wt_vox != ok.vox_wt).sum()), bool((ok.wt_vox == ok.vox_wt).all()))
CHECKS.add("Z-score đạt trên mọi ca", "mean<1e-2, std-err<1e-2 (float16)", f"{ok.max_abs_zmean.max():.1e}; {ok.max_abs_zstd_err.max():.1e}", ok.max_abs_zmean.max() < 1e-2 and ok.max_abs_zstd_err.max() < 1e-2)
sp = ok.split.value_counts().to_dict(); exp = {"train": 1000, "val": 125, "test": 126} if MAX_CASES is None and RUN_SPLITS == ["train", "val", "test"] else sp
CHECKS.add("số ca mỗi tập", exp, sp, sp == exp)
files_on_disk = {p.stem for p in CASES_DIR.glob("*.npz") if not p.name.endswith(".tmp.npz")}
CHECKS.add("không có NPZ ngoài manifest / không có file dở dang", "0", len(files_on_disk ^ set(ok.case_id)) + len(list(CASES_DIR.glob("*.tmp.npz"))), files_on_disk == set(ok.case_id) and not list(CASES_DIR.glob("*.tmp.npz")))
tot_gb = ok.npz_mb.sum() / 1024
print(f"tổng dung lượng NPZ: {tot_gb:.2f} GB | trung bình {ok.npz_mb.mean():.1f} MB/ca | {ok.seconds.mean():.1f} s/ca")
print(ok.groupby("split")[["et_vox", "wt_vox", "npz_mb"]].median().round(0).to_string())
json.dump({"n_success": n_ok, "n_failed": n_fail, "total_gb": tot_gb, "mean_seconds_per_case": float(ok.seconds.mean()), "image_dtype": str(IMAGE_DTYPE.__name__ if hasattr(IMAGE_DTYPE, "__name__") else IMAGE_DTYPE),
           "stopped_early": stopped_early}, open(OUT / "e1_qc_report.json", "w"), indent=2)
json.dump({"crop_margin": spatial.CROP_MARGIN, "image_dtype": str(IMAGE_DTYPE.__name__), "split_sha256": SPLIT_SHA256, "run_splits": RUN_SPLITS, "max_cases": MAX_CASES,
           "normalization": "per-modality Z-score on non-zero foreground", "orientation": "canonical RAS (nibabel.as_closest_canonical)", "resampling": "none"}, open(OUT / "e1_config.json", "w"), indent=2)
'''))
    c.append(code(FINAL))
    c += footer("1. *Save Version → Save & Run All (Commit)* để output được lưu. Tải ZIP nếu muốn lưu thêm bản trên máy.\n"
                "2. Tạo **Kaggle Dataset `brats-e1-preprocessed`** từ thư mục output `brats_e1_full/` (gồm `cases/`, `metadata/`, `e1_full_manifest.csv`). Notebook sau chỉ cần Add Input dataset này (không cần TAR nữa, trừ notebook 04 mục khôi phục tùy chọn).\n"
                "3. **Điều kiện sang notebook 04:** `PASS` với 1.251/1.251 ca thành công, 0 lỗi, thể tích ET/WT khớp E0. Nếu phiên bị ngắt, chạy lại notebook với output cũ làm input (đặt lại `CASES_DIR` copy) — các ca xong sẽ được bỏ qua.")
    return c


# ======================================================================= 04  E2 pilot
def nb04():
    c = header(
        "BRATS_E2_Training_Pilot — kiểm tra khả thi huấn luyện 3D U-Net (chỉ dùng ca TRAIN)",
        "Chứng minh hệ thống **huấn luyện được** và **đo chi phí thật**: tensor đúng, forward/backward ổn, loss hữu hạn, overfit được vài ca, VRAM/thời gian theo patch 64³/96³/128³, "
        "sliding-window inference toàn volume, khôi phục về không gian gốc và lưu NIfTI. Kết quả quyết định patch size và ngân sách GPU cho TN1.",
        "- **Patch**: ảnh 3D quá lớn để đưa nguyên vào GPU, nên mỗi lần huấn luyện chỉ lấy một khối nhỏ (patch). Khi suy luận dùng **sliding window** (trượt patch có chồng lấn 50%, trộn Gaussian) rồi ghép lại.\n"
        "- **Optimizer step vs micro-batch**: với `batch=1` và gradient accumulation `k`, một *optimizer step* gồm `k` micro-batch. Ta đếm theo **optimizer step**.\n"
        "- **AMP**: tính toán 16-bit trộn để giảm VRAM/tăng tốc.\n"
        "- **Overfit test**: cho mô hình học thuộc 8 ca. Nếu *không* học thuộc nổi thì pipeline có lỗi (nhãn/lệch trục/loss). Dice cao ở E2 **không phải** mục tiêu và **không** là kết quả nghiên cứu.\n"
        "- **Leakage**: E2 cũ chia ngẫu nhiên 20 ca pilot thành train/val và có thể dùng cả ca thuộc Val/Test. Bản này **chỉ** lấy ca Train từ `split.csv`; Val chỉ để theo dõi.",
        COMMON_INPUT_SRC + "- `brats-e1-preprocessed` (output notebook 03; cần ít nhất 32 ca Train và 4 ca Val).\n- `brats2021-research-manifests` (có `split.csv`).\n- *(tùy chọn)* `BraTS2021_Training_Data.tar` để so ground truth khôi phục với SEG gốc từ TAR.\n- **GPU T4 bật** (Settings → Accelerator).",
        "`e2_config.json`, `e2_input_inventory.csv`, `e2_vram_profile.csv`, `e2_training_log.csv`, `e2_summary.json`, `e2_unet3d_pilot_best.pth`, `e2_overfit_curve.png`, `e2_training_curves.png`, `e2_patch_inference_preview.png`, `predictions/*.nii.gz`, `training_budget_PROPOSAL.json`, ZIP.")
    c += setup_cells("BRATS_E2_Training_Pilot", "brats_e2_pilot", need_gpu=True)
    c.append(md("## 1. Đầu vào: split khóa + chọn ca (chỉ Train) + cấu hình"))
    c.append(code(r'''
import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from brats_core import splits, data, components as C, losses as L, spatial, metrics, inference, repro
from brats_core.experiment import evaluate_ids
from brats_core.train import train, count_params
from brats_core.constants import SPLIT_SHA256

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPLIT_CSV = find_one("split.csv", roots=("/kaggle/input",)); SPLIT_DF = splits.verify_split_file(SPLIT_CSV)      # DỪNG nếu thiếu/khác hash
cands = sorted({p.parent for p in Path("/kaggle/input").rglob("*.npz") if p.parent.name == "cases"}, key=lambda d: -len(list(d.glob("*.npz"))))
NPZ_DIR = cands[0] if cands else find_dir_containing("*.npz", "cases"); META_DIR = NPZ_DIR.parent / "metadata"
AVAIL = {p.stem for p in NPZ_DIR.glob("*.npz")}
print("NPZ_DIR:", NPZ_DIR, "| số NPZ:", len(AVAIL), "| device:", DEVICE)

TRAIN_AVAIL = [i for i in splits.ids_of(SPLIT_DF, "train") if i in AVAIL]
VAL_AVAIL = [i for i in splits.ids_of(SPLIT_DF, "val") if i in AVAIL]
N_OVERFIT, N_PILOT, N_VAL_MON = 8, 32, 4
rng = np.random.default_rng(42)
PILOT_IDS = sorted(rng.choice(TRAIN_AVAIL, size=min(N_PILOT, len(TRAIN_AVAIL)), replace=False).tolist())
OVERFIT_IDS = PILOT_IDS[:N_OVERFIT]; VAL_MON = VAL_AVAIL[:N_VAL_MON]
splits.assert_ids_in_split(PILOT_IDS + OVERFIT_IDS, SPLIT_DF, allowed=("train",))                    # leakage guard
splits.assert_ids_in_split(VAL_MON, SPLIT_DF, allowed=("val",))
CFG = {"seed": 2027, "patch_main": 96, "patch_sweep": [64, 96, 128], "base_filters": 16, "amp": True, "lr_main": 2e-4, "weight_decay": 1e-5,
       "overfit": {"steps": 300, "lr": 1e-3, "ids": OVERFIT_IDS, "p_tumor": 1.0}, "pilot": {"steps": 1500, "val_every": 500, "ids": PILOT_IDS, "val_monitor_ids": VAL_MON},
       "split_sha256": SPLIT_SHA256, "split_used_for_training": "train only"}
(OUT / "e2_config.json").write_text(json.dumps(CFG, indent=2))
inv = pd.DataFrame({"case_id": PILOT_IDS + VAL_MON, "role": ["train_pilot"] * len(PILOT_IDS) + ["val_monitor"] * len(VAL_MON)}); inv["overfit"] = inv.case_id.isin(OVERFIT_IDS)
inv.to_csv(OUT / "e2_input_inventory.csv", index=False)
CHECKS.add("đủ ca Train/Val đã tiền xử lý", f"≥{N_PILOT} train, ≥{N_VAL_MON} val", f"{len(TRAIN_AVAIL)} train, {len(VAL_AVAIL)} val", len(TRAIN_AVAIL) >= N_PILOT and len(VAL_AVAIL) >= N_VAL_MON)
CHECKS.add("E2 chỉ dùng ca Train để huấn luyện", "100% train", "assert passed", True)
repro.set_seed(CFG["seed"])
'''))
    c.append(md("## 2. Kiểm tra NPZ thật và tensor đầu vào"))
    c.append(code(r'''
rows = []
for cid in PILOT_IDS[:5]:
    img, seg, fg = data.load_case(NPZ_DIR / f"{cid}.npz"); rows.append({"case": cid, "image": img.shape, "dtype_in_ram": str(img.dtype), "seg_labels": sorted(np.unique(seg).tolist()), "z_min": float(img.min()), "z_max": float(img.max())})
print(pd.DataFrame(rows).to_string(index=False))
ds = data.PatchDataset(PILOT_IDS, NPZ_DIR, (96, 96, 96), SPLIT_DF, seed=1, n_samples=8)
b = ds[0]; print("patch tensor:", b["image"].shape, b["image"].dtype, "| seg:", b["seg"].shape, b["seg"].dtype)
CHECKS.add("tensor patch (4,96,96,96) float32 / seg (96,96,96) long", "đúng", f"{tuple(b['image'].shape)} {b['image'].dtype}", tuple(b["image"].shape) == (4, 96, 96, 96) and b["image"].dtype == torch.float32 and b["seg"].dtype == torch.long)
CHECKS.add("giá trị ảnh hữu hạn", "finite", bool(torch.isfinite(b["image"]).all()), bool(torch.isfinite(b["image"]).all()))
'''))
    c.append(md("## 3. DataLoader, tỷ lệ patch tâm-u và lượng u được giữ lại\nĐo thời gian nạp dữ liệu (đọc NPZ + cắt patch + augmentation) — quan trọng vì mỗi step phải đọc một volume nén."))
    c.append(code(r'''
ds = data.PatchDataset(PILOT_IDS, NPZ_DIR, (96, 96, 96), SPLIT_DF, seed=3, n_samples=40)
dl = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=2, shuffle=False)
t0 = time.time(); tum, etfrac = [], []
for i, bt in enumerate(dl):
    tum.append(bt["tumor_centered"].item()); etfrac.append(float((bt["seg"] == 3).float().mean()))
load_s = (time.time() - t0) / len(ds)
print(f"nạp dữ liệu: {load_s:.2f}s/patch (2 workers) | patch tâm-u: {np.mean(tum):.2f} | patch có ET: {np.mean([e > 0 for e in etfrac]):.2f}")
LOAD_S = load_s
CHECKS.add("DataLoader chạy, ~50% patch tâm-u", "0.3–0.7 (40 mẫu)", round(float(np.mean(tum)), 2), 0.3 <= np.mean(tum) <= 0.7)
'''))
    c.append(md("## 4. Mô hình 3D U-Net, forward/backward trên patch thật"))
    c.append(code(r'''
model = C.UNet3D(base=CFG["base_filters"]).to(DEVICE); NP = count_params(model); print(f"3D U-Net (base={CFG['base_filters']}): {NP/1e6:.2f} M tham số")
lossf = L.CEDiceLoss(); x = b["image"][None].to(DEVICE); y = b["seg"][None].to(DEVICE)
with torch.autocast(device_type=DEVICE, enabled=CFG["amp"] and DEVICE == "cuda"):
    out = model(x); loss = lossf(out, y)
loss.backward(); gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)))
print("logits:", tuple(out.shape), "| loss:", float(loss), "| grad-norm:", gnorm)
CHECKS.add("forward: logits (1,4,96,96,96)", "đúng", tuple(out.shape), tuple(out.shape) == (1, 4, 96, 96, 96))
CHECKS.add("loss hữu hạn, gradient hữu hạn", "finite", f"{float(loss):.3f}; {gnorm:.2e}", bool(torch.isfinite(loss)) and np.isfinite(gnorm) and gnorm > 0)
del model, out, loss; torch.cuda.empty_cache() if DEVICE == "cuda" else None
'''))
    c.append(md("## 5. Đo VRAM và thời gian mỗi step theo patch size (AMP, batch 1)\n"
                "Dùng tensor ngẫu nhiên (đo tính toán thuần). `OOM` được ghi lại như một kết quả hợp lệ, không phải lỗi notebook."))
    c.append(code(r'''
def profile_patch(P, base=16, steps=14, warm=4, amp=True):
    if DEVICE != "cuda": return {"patch": P, "status": "NO_GPU"}
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        m = C.UNet3D(base=base).to(DEVICE); opt = torch.optim.AdamW(m.parameters(), 2e-4, weight_decay=1e-5); sc = torch.amp.GradScaler("cuda", enabled=amp); lf = L.CEDiceLoss()
        xx = torch.randn(1, 4, P, P, P, device=DEVICE); yy = torch.randint(0, 4, (1, P, P, P), device=DEVICE); ts = []
        for i in range(steps):
            torch.cuda.synchronize(); t = time.perf_counter(); opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp): l = lf(m(xx), yy)
            sc.scale(l).backward(); sc.step(opt); sc.update(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        ts = np.array(ts[warm:]); r = {"patch": P, "status": "ok", "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3, "step_median_s": float(np.median(ts)), "step_p90_s": float(np.quantile(ts, .9))}
    except torch.cuda.OutOfMemoryError:
        r = {"patch": P, "status": "OOM"}
    del_vars = [k for k in ("m", "opt", "xx", "yy", "l") if k in locals()]; torch.cuda.empty_cache(); return r
PROF = pd.DataFrame([profile_patch(P, CFG["base_filters"], amp=CFG["amp"]) for P in CFG["patch_sweep"]]); PROF.to_csv(OUT / "e2_vram_profile.csv", index=False); print(PROF.to_string(index=False))
TOTAL_VRAM = ENV["vram_gb"]
CHECKS.add("đo được VRAM + step time cho ≥1 patch size", "status ok", PROF.status.tolist(), bool((PROF.status == "ok").any()))
'''))
    c.append(md("## 6. Overfit test (8 ca Train, patch tâm-u, không augmentation)\n"
                "Tiêu chí *kiểm tra kỹ thuật* (không phải kết quả nghiên cứu): loss giảm ≥50% và Dice trung bình ET/TC/WT trên các patch huấn luyện ≥0.6. Nếu FAIL: kiểm tra lại nhãn/trục/loss trước khi làm bất cứ thí nghiệm nào khác."))
    c.append(code(r'''
repro.set_seed(CFG["seed"])
ov_ds = data.PatchDataset(OVERFIT_IDS, NPZ_DIR, (96, 96, 96), SPLIT_DF, seed=5, n_samples=CFG["overfit"]["steps"], augment_on=False, p_tumor=1.0)
ov_model = C.UNet3D(base=CFG["base_filters"])
ov_res = train(ov_model, L.CEDiceLoss(), ov_ds, OUT / "overfit_run", CFG["overfit"]["steps"], None, lr=CFG["overfit"]["lr"], amp=CFG["amp"], device=DEVICE, num_workers=2, resume=False, log_every=10)
lg = pd.read_csv(OUT / "overfit_run" / "training_log.csv")
plt.figure(figsize=(5, 3.5)); plt.plot(lg.optimizer_step, lg.loss); plt.xlabel("optimizer step"); plt.ylabel("CE+Dice"); plt.title("Overfit 8 ca"); plt.tight_layout(); plt.savefig(OUT / "e2_overfit_curve.png", dpi=120); plt.close()
ov_model.to(DEVICE).eval(); dices = []
with torch.no_grad():
    for k in range(16):
        it = ov_ds[k]; pr = ov_model(it["image"][None].to(DEVICE)).argmax(1)[0].cpu().numpy(); gt = it["seg"].numpy()
        dices.append([metrics.dice(pr == 3, gt == 3), metrics.dice(np.isin(pr, [1, 3]), np.isin(gt, [1, 3])), metrics.dice(pr > 0, gt > 0)])
dices = np.array(dices).mean(0); first, last = float(lg.loss.iloc[:3].mean()), float(lg.loss.iloc[-3:].mean())
print(f"loss {first:.3f} -> {last:.3f} | Dice trên patch huấn luyện  ET {dices[0]:.2f}  TC {dices[1]:.2f}  WT {dices[2]:.2f}")
CHECKS.add("overfit: loss giảm ≥50%", "≤0.5x", f"{first:.3f}->{last:.3f}", last <= 0.5 * first)
CHECKS.add("overfit: Dice TB ET/TC/WT ≥ 0.6 trên patch huấn luyện", "≥0.6", f"{dices.mean():.2f}", dices.mean() >= 0.6)
del ov_model; torch.cuda.empty_cache() if DEVICE == "cuda" else None
'''))
    c.append(md("## 7. Huấn luyện pilot ngắn (32 ca Train; theo dõi trên 4 ca Val)\n"
                "Cấu hình theo thiết kế: AdamW 2e-4, weight decay 1e-5, CE+Dice vùng, patch 96³, 50% tâm-u + augmentation. Chỉ 1.500 optimizer step (pilot kỹ thuật; thiết kế dùng 10.000 bước cho pilot hội tụ — xem `OPEN_QUESTIONS.md` Q2). "
                "Val dùng **chỉ để theo dõi/chọn checkpoint pilot**."))
    c.append(code(r'''
repro.set_seed(CFG["seed"]); P = CFG["pilot"]
tr_ds = data.PatchDataset(P["ids"], NPZ_DIR, (96, 96, 96), SPLIT_DF, seed=CFG["seed"], n_samples=P["steps"], allowed=("train",))
pm = C.UNet3D(base=CFG["base_filters"])
val_fn = lambda m: {"mdice": float(evaluate_ids(m, P["val_monitor_ids"], NPZ_DIR, (96, 96, 96), DEVICE, amp=CFG["amp"])["mdice"].mean())}
t0 = time.time()
PRES = train(pm, L.CEDiceLoss(), tr_ds, OUT / "pilot_run", P["steps"], val_fn, P["val_every"], CFG["lr_main"], 1e-5, 1, CFG["amp"], DEVICE, 2, CFG["seed"], resume=False, log_every=25)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in PRES.items()})
plog = pd.read_csv(OUT / "pilot_run" / "training_log.csv"); plog.to_csv(OUT / "e2_training_log.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5)); ax[0].plot(plog.optimizer_step, plog.loss); ax[0].set_title("train loss"); v = plog.dropna(subset=["val_mdice"]); ax[1].plot(v.optimizer_step, v.val_mdice, "o-"); ax[1].set_title("val mDice (4 ca, theo dõi)")
plt.tight_layout(); plt.savefig(OUT / "e2_training_curves.png", dpi=120); plt.close()
shutil.copy(PRES["checkpoint_best"], OUT / "e2_unet3d_pilot_best.pth")
CHECKS.add("training hoàn thành đủ số optimizer step", P["steps"], PRES["optimizer_steps"], PRES["optimizer_steps"] == P["steps"])
CHECKS.add("loss hữu hạn suốt quá trình", "finite", bool(np.isfinite(plog.loss).all()), bool(np.isfinite(plog.loss).all()))
CHECKS.add("checkpoint đã lưu và nạp lại được", "ok", (OUT / "e2_unet3d_pilot_best.pth").exists(), (OUT / "e2_unet3d_pilot_best.pth").exists())
'''))
    c.append(md("## 8. Inference toàn volume (sliding window) + khôi phục về không gian gốc + lưu NIfTI\n"
                "Mỗi ca Val theo dõi: dự đoán → metric trên không gian đã crop → **khôi phục về shape/orientation gốc** → lưu `.nii.gz`. "
                "Nếu đã Add Input TAR: so sánh *ground truth khôi phục từ NPZ* với **SEG gốc đọc từ TAR** (phải bằng nhau tuyệt đối)."))
    c.append(code(r'''
ck = torch.load(OUT / "e2_unet3d_pilot_best.pth", map_location="cpu"); im = C.UNet3D(base=CFG["base_filters"]); im.load_state_dict(ck["model"]); im.to(DEVICE).eval()
(OUT / "predictions").mkdir(exist_ok=True); TAR = find_one("BraTS2021_Training_Data.tar", required=False); INDEX = find_one("brats2021_tar_index.csv", roots=("/kaggle/input",), required=False)
inf_rows = []
for cid in VAL_MON[:2]:
    img, seg, fg = data.load_case(NPZ_DIR / f"{cid}.npz"); meta = spatial.load_meta(META_DIR / f"{cid}.json")
    t = time.perf_counter(); probs = inference.sliding_window_probs(lambda z: im(z), img, (96, 96, 96), overlap=0.5, device=DEVICE, amp=CFG["amp"]); dt = time.perf_counter() - t
    pred = probs.argmax(0).numpy().astype(np.uint8); mm = metrics.evaluate_case(pred, seg)
    nat_pred, aff = spatial.restore_volume(pred, meta, native_labels=True); spatial.save_nifti(nat_pred, aff, OUT / "predictions" / f"{cid}_pred.nii.gz")
    nat_gt, _ = spatial.restore_volume(seg, meta, native_labels=True); same = None
    if TAR is not None and INDEX is not None:
        from brats_core import tar_io; import tarfile
        lk = tar_io.lookup_from_index(pd.read_csv(INDEX))
        with tarfile.open(TAR, mode="r:") as tar: orig = np.asarray(tar_io.read_nifti_from_tar(tar, lk[(cid, "seg")]).dataobj).astype(np.uint8)
        same = bool(np.array_equal(orig, nat_gt))
    inf_rows.append({"case_id": cid, "infer_s": round(dt, 1), "mdice": mm["mdice"], "dice_ET": mm["dice_ET"], "dice_TC": mm["dice_TC"], "dice_WT": mm["dice_WT"], "restored_shape_ok": nat_pred.shape == tuple(meta["original_components"]["seg"]["shape"]),
                     "labels_native": sorted(np.unique(nat_pred).tolist()), "gt_restored_equals_original_seg_from_TAR": same})
INF = pd.DataFrame(inf_rows); print(INF.to_string(index=False)); INF.to_csv(OUT / "e2_inference_cases.csv", index=False)
from brats_core.viz import plot_case_overlay
plot_case_overlay(img, seg, pred, path=OUT / "e2_patch_inference_preview.png", title=f"{cid} (pilot, KHÔNG phải kết quả nghiên cứu)")
CHECKS.add("sliding-window inference chạy trên volume đầy đủ", "ok", f"{len(INF)} ca", len(INF) >= 1)
CHECKS.add("khôi phục về shape gốc + nhãn ⊂ {0,1,2,4}", "đúng", INF.restored_shape_ok.tolist(), bool(INF.restored_shape_ok.all()) and all(set(l) <= {0, 1, 2, 4} for l in INF.labels_native))
if INF.gt_restored_equals_original_seg_from_TAR.notna().any():
    CHECKS.add("GT khôi phục == SEG gốc từ TAR (tuyệt đối)", True, INF.gt_restored_equals_original_seg_from_TAR.tolist(), bool(INF.gt_restored_equals_original_seg_from_TAR.all()))
else:
    CHECKS.add("GT khôi phục == SEG gốc từ TAR", "cần Add Input TAR", "bỏ qua", False, critical=False)
'''))
    c.append(md("## 9. Ngân sách GPU từ số liệu **đo được** và đề xuất cấu hình\n"
                "Bảng dưới là phép nhân số học từ thời gian step *đo ở mục 5* (compute thuần) và thời gian nạp dữ liệu *đo ở mục 3*; **chưa** gồm thời gian validation/inference, và là ngoại suy tuyến tính. "
                "Đề xuất patch = patch lớn nhất chạy được với VRAM ≤ 85% tổng (để chừa chỗ cho refiner/context ở TN1–TN2). **Đây là đề xuất để bạn/giảng viên xác nhận, không tự áp dụng.**"))
    c.append(code(r'''
ok = PROF[PROF.status == "ok"].copy()
if len(ok):
    ok["eff_step_s"] = np.maximum(ok.step_median_s, LOAD_S / 2)       # 2 workers nạp song song: bước chậm hơn quyết định
    ok["hours_10k_steps"] = ok.eff_step_s * 10_000 / 3600; ok["hours_40k_steps"] = ok.eff_step_s * 40_000 / 3600; ok["fits_85pct_vram"] = ok.peak_vram_gb <= 0.85 * TOTAL_VRAM
    print(ok[["patch", "peak_vram_gb", "step_median_s", "eff_step_s", "hours_10k_steps", "hours_40k_steps", "fits_85pct_vram"]].round(2).to_string(index=False)); ok.to_csv(OUT / "e2_budget_estimate.csv", index=False)
    rec_patch = int(ok[ok.fits_85pct_vram].patch.max()) if ok.fits_85pct_vram.any() else None
else:
    rec_patch = None
val_s = float(INF.infer_s.median()) if len(INF) else None
prop = {"STATUS": "PROPOSAL - đổi tên thành training_budget.json sau khi đã review với giảng viên", "patch": rec_patch, "base_filters": CFG["base_filters"], "max_steps": 40000, "val_every": 1000, "grad_accum": 1, "amp": CFG["amp"],
        "step_time_median_s_measured": float(ok[ok.patch == rec_patch].step_median_s.iloc[0]) if rec_patch else None, "load_s_per_patch_measured": LOAD_S, "val_infer_s_per_case_measured": val_s, "gpu": ENV["gpu"], "vram_gb": ENV["vram_gb"]}
(OUT / "training_budget_PROPOSAL.json").write_text(json.dumps(prop, indent=2)); print(prop)
CHECKS.add("đo được thời gian step + thời gian inference/ca", "có số đo", f"step={prop['step_time_median_s_measured']}, infer={val_s}", prop["step_time_median_s_measured"] is not None and val_s is not None)
summary = {"model": "3D U-Net (own PyTorch)", "params_M": NP / 1e6, "pilot": {k: PRES[k] for k in ("optimizer_steps", "micro_batches", "runtime_s", "step_time_median_s", "peak_vram_gb", "best_val")}, "overfit_dice_ET_TC_WT": dices.tolist(),
           "profile": PROF.to_dict("records"), "load_s_per_patch": LOAD_S, "inference": INF.to_dict("records"), "proposal": prop, "note": "pilot kỹ thuật; không phải kết quả nghiên cứu"}
(OUT / "e2_summary.json").write_text(json.dumps(summary, indent=2, default=str))
'''))
    c.append(code(FINAL))
    c += footer("1. Tải ZIP; xem `e2_vram_profile.csv`, `e2_overfit_curve.png`, `e2_patch_inference_preview.png`.\n"
                "2. **Gửi lại cho người review** (hoặc cho tôi): `e2_summary.json`, `e2_vram_profile.csv`, `e2_training_log.csv`, `checks.json`.\n"
                "3. Sau khi xem lại `training_budget_PROPOSAL.json` với giảng viên, tạo file **`training_budget.json`** (sửa nếu cần) và đưa vào Kaggle Dataset `brats-configs` — các notebook TN1–TN5 bắt buộc có file này.\n"
                "4. **Điều kiện sang TN1.1:** `PASS` (đặc biệt overfit, inference, khôi phục), `training_budget.json` đã được xác nhận.")
    return c
