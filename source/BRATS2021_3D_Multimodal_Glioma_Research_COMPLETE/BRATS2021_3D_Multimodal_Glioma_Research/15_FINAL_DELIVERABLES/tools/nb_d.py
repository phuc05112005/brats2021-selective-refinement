from nbtools import *
from nb_a import COMMON_INPUT_SRC
from nb_c import TN_COMMON

TN3_INPUT = (COMMON_INPUT_SRC + "- `brats-e1-preprocessed`, `brats2021-research-manifests` (`split.csv`), `brats-configs` (`training_budget.json`).\n"
             "- **`final_model.json`** (khóa mô hình cuối, tạo bằng ô *create_lock* ở notebook 12 sau khi giảng viên duyệt) + các checkpoint được khóa (Add Input output của TN1/TN2).\n- **GPU T4 bật**.")

TN3_COMMON = TN_COMMON.replace('''try:
    BUDGET = json.loads(Path(find_one("training_budget.json", roots=("/kaggle/input",))).read_text())''', '''try:
    BUDGET = json.loads(Path(find_one("training_budget.json", roots=("/kaggle/input",))).read_text())''') + r'''
from brats_core import lock
FINAL_JSON = find_one("final_model.json", roots=("/kaggle/input",), required=False)
LOCKDOC = lock.verify_lock(FINAL_JSON, checkpoint_root="/kaggle/input") if FINAL_JSON else None      # PermissionError nếu chưa khóa / checkpoint bị sửa
CHECKS.add("final_model.json đã khóa, checkpoint nguyên vẹn (SHA256)", "locked", bool(LOCKDOC), bool(LOCKDOC))
if not LOCKDOC:
    raise PermissionError("TEST BỊ KHÓA: chưa có final_model.json hợp lệ. Hoàn thành TN1–TN2, rồi tạo lock (ô create_lock ở notebook 12).")
TEST_IDS = [i for i in splits.ids_of(SPLIT_DF, "test") if (NPZ_DIR / f"{i}.npz").exists()]
CHECKS.add("đủ 126 ca Test đã tiền xử lý", 126, len(TEST_IDS), len(TEST_IDS) == 126)
FULL_STEPS = int(BUDGET["max_steps"])
'''


LOAD_HELPER = r"""
def load_locked(name):
    ck = LOCKDOC["checkpoints"][name]; ckp = Path(ck["path"]); hits = [ckp] if ckp.exists() else list(Path("/kaggle/input").rglob(ckp.name))
    return E.load_run_model(hits[0].parent, DEVICE)
"""


def eval_helpers():
    return LOAD_HELPER + r"""
def eval_test(model, cfg, ids=None, **kw):
    if DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()
    df = E.evaluate_ids(model, ids or TEST_IDS, NPZ_DIR, cfg.patch, DEVICE, amp=cfg.amp, **kw)
    return df, (torch.cuda.max_memory_allocated() / 1024**3 if DEVICE == "cuda" else None)
"""


# ======================================================================= 12 benchmark
def nb12():
    c = header("BRATS_TN3_1_Benchmark — so sánh S01–S18 trên Test",
        "Đánh giá **một lần, đúng quy trình** các mô hình *thực sự có checkpoint/dự đoán* trên 126 ca Test bằng **cùng một evaluator**, kèm Params/FLOPs/VRAM/thời gian. Mô hình chưa chạy được ghi rõ **chưa tái lập**; số từ bài báo khác nằm ở bảng *riêng*, không trộn.",
        "- **Test chỉ mở sau khi khóa mô hình cuối** (`final_model.json` + SHA256 checkpoint). Notebook từ chối chạy nếu chưa khóa hoặc checkpoint bị sửa sau khi khóa.\n- **Ba nguồn kết quả**: (1) tự huấn luyện & đánh giá ở đây; (2) dự đoán từ framework ngoài (nnU-Net…) được đánh giá bằng cùng evaluator; (3) số trong bài báo (khác protocol) — chỉ để tham khảo.\n"
        "- **Không đưa số paper vào bảng như thể ta tự chạy cùng điều kiện.**",
        TN3_INPUT + "\n- *(tùy chọn)* thư mục dự đoán Test của framework ngoài cho S04–S12.",
        "`benchmark_results.csv`, `benchmark_per_patient.csv`, `benchmark_registry.csv`, `literature_reported_TEMPLATE.csv`, `final_model_TEMPLATE.json`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN3_1_Benchmark", "brats_tn3_1_benchmark", need_gpu=True)
    c.append(md("## 0. Tạo file khóa mô hình cuối (chạy **một lần**, sau khi giảng viên duyệt cấu hình Ours)\nÔ này *không* nằm trong luồng tự động: sửa đường dẫn rồi chạy ở một phiên riêng, tải `final_model.json` lên Kaggle Dataset `brats-configs`."))
    c.append(code(r'''
# CHỈ CHẠY SAU KHI ĐÃ DUYỆT. Điền đường dẫn checkpoint_best.pth của từng mô hình sẽ đưa vào benchmark (tên: S01..S18).
CREATE_LOCK = False
if CREATE_LOCK:
    from brats_core import lock
    # config: SAO CHÉP từ lock_TN2_2.json đã duyệt (bắt buộc đủ 5 khóa backbone/context/refiner/fusion/guidance)
    doc = lock.create_lock("/kaggle/working/final_model.json", name="Ours", config={"backbone": "B1", "context": "C0", "context_kwargs": {}, "refiner": "R0", "refiner_kwargs": {}, "fusion": "F0", "guidance": "M8"},
        checkpoints={"S18": "/kaggle/input/<tn2>/runs/<tag>/checkpoint_best.pth", "S01": "/kaggle/input/<tn1>/runs/<tag>/checkpoint_best.pth"},
        loss="CE+Dice(region)", inference={"overlap": 0.5, "gaussian": True}, tta="none/8-flip", postprocess="none", metrics=["mdice", "nsd1_ET", "mhd95"],
        validation_selection_evidence="selection_TN2_*.json + biên bản duyệt")
    print(doc)
'''))
    c.append(code(TN3_COMMON + eval_helpers()))
    c.append(md("## 1. Sổ đăng ký S01–S18: mỗi mô hình ở trạng thái nào?"))
    c.append(code(r'''
REG = pd.DataFrame([
 ("S01", "3D U-Net", "B1", "own PyTorch"), ("S02", "DynUNet", "B2", "MONAI wrapper (cần MONAI tương thích)"), ("S03", "SegResNet", "B3", "MONAI wrapper"),
 ("S04", "nnU-Net v2 3d_fullres", "B5", "external pipeline"), ("S05", "nnU-Net v2 ResEnc M", "B6", "external pipeline"), ("S06", "MedNeXt-S", "B4", "external repo"),
 ("S07", "TransBTS", "-", "external repo (xác minh mã)"), ("S08", "UNETR", "-", "có điều kiện: MONAI UNETR + GPU"), ("S09", "Swin UNETR", "-", "MONAI SwinUNETR (chưa có trong brats_core)"),
 ("S10", "CKD-TransBTS", "-", "external repo"), ("S11", "SegMamba", "-", "external repo + CUDA kernels"), ("S12", "SegMamba-V2", "-", "external repo"),
 ("S13", "Zhou & Zhu", "-", "literature only"), ("S14", "BUFNet", "-", "literature only (xác minh mã)"), ("S15", "Yang et al.", "-", "literature only"),
 ("S16", "CondSEB-Net", "-", "literature only"), ("S17", "TriAx-TCNet", "-", "literature only"), ("S18", "Ours", "-", "own (final_model.json)")],
 columns=["id", "model", "backbone_id", "implementation"])
REG["checkpoint_locked"] = REG.id.isin(LOCKDOC["checkpoints"].keys())
EXT_PRED_DIRS = {}      # {"S04": "/kaggle/input/nnunet-test-preds", ...}  (NIfTI nhãn gốc 0/1/2/4, không gian gốc, tên BraTS2021_xxxxx.nii.gz)
REG["external_predictions"] = REG.id.isin(EXT_PRED_DIRS.keys())
REG["how_obtained"] = np.where(REG.checkpoint_locked, "self-trained, evaluated here", np.where(REG.external_predictions, "external predictions, evaluated here", np.where(REG.implementation.str.startswith("literature"), "literature only (không so trực tiếp)", "NOT reproduced")))
REG.to_csv(OUT / "benchmark_registry.csv", index=False); print(REG[["id", "model", "implementation", "how_obtained"]].to_string(index=False))
pd.DataFrame(columns=["id", "model", "reported_metric", "value", "dataset_and_split", "source_DOI", "note"]).to_csv(OUT / "literature_reported_TEMPLATE.csv", index=False)
CHECKS.add("S18 (Ours) có checkpoint khóa", True, "S18" in LOCKDOC["checkpoints"], "S18" in LOCKDOC["checkpoints"])
'''))
    c.append(md("## 2. Đánh giá trên Test bằng cùng evaluator + chi phí tính toán"))
    c.append(code(r'''
from brats_core import analysis
rows, perpat = [], []
for sid in REG[REG.checkpoint_locked].id:
    model, cfg = load_locked(sid); df, vram = eval_test(model, cfg); df.insert(0, "model_id", sid); perpat.append(df)
    pc = profiling.count_flops(model, cfg.patch) if DEVICE == "cpu" or True else None
    rows.append({"id": sid, "n": len(df), "params_M": C.n_params(model) / 1e6, "GFLOPs_per_patch": pc / 1e9, "peak_vram_GB": vram, "sec_per_case_median": float(df.infer_s.median()), "how": "self-trained, evaluated here"})
for sid, d in EXT_PRED_DIRS.items():
    df = analysis.evaluate_prediction_dir(d, TEST_IDS, NPZ_DIR, META_DIR); df.insert(0, "model_id", sid); perpat.append(df)
    rows.append({"id": sid, "n": int((df.status == "evaluated").sum()), "how": "external predictions, evaluated here"})
PP = pd.concat(perpat, ignore_index=True); PP.to_csv(OUT / "benchmark_per_patient.csv", index=False)
st = PP["status"].fillna("evaluated") if "status" in PP else pd.Series("evaluated", index=PP.index)
agg = PP[st == "evaluated"].groupby("model_id").agg(**{f"{m}_{s}": (m, s) for m in ["dice_ET", "dice_TC", "dice_WT", "mhd95", "nsd1_ET", "nsd2_ET", "mdice"] for s in ["mean", "std"]}).round(4)
RES = pd.DataFrame(rows).merge(agg, left_on="id", right_index=True, how="left"); RES.to_csv(OUT / "benchmark_results.csv", index=False)
print(RES[["id", "how", "n", "mdice_mean", "dice_ET_mean", "dice_TC_mean", "dice_WT_mean", "mhd95_mean", "nsd1_ET_mean", "params_M", "GFLOPs_per_patch", "peak_vram_GB", "sec_per_case_median"]].to_string(index=False))
CHECKS.add("mọi mô hình trong bảng đã chạy trên đủ 126 ca Test", "126", RES.n.tolist(), bool((RES.n == 126).all()))
CHECKS.add("các mô hình chưa chạy được ghi 'NOT reproduced' (không có số)", "đúng", int((REG.how_obtained == "NOT reproduced").sum()), True, critical=False)
'''))
    c.append(code(FINAL))
    c += footer("1. Gửi `benchmark_results.csv`, `benchmark_registry.csv`.\n2. Điền `literature_reported_TEMPLATE.csv` bằng tay (kèm DOI, dataset, split) và trình bày thành bảng **riêng** trong paper.\n3. **Điều kiện sang 13:** mô hình Ours đã khóa và benchmark PASS. Không chỉnh cấu hình Ours sau khi đã xem kết quả Test.")
    return c


# ======================================================================= 13 ablation
def nb13():
    c = header("BRATS_TN3_2_Ablation — A0–A10",
        "Loại bỏ/thay từng thành phần của Ours để biết **thành phần nào thực sự đóng góp**. Chỉ giữ các hàng ứng với thành phần *có trong Ours*; hàng không áp dụng được ghi rõ lý do. Cùng split, cùng seed trong phép so sánh tương ứng.",
        "- **Ablation**: huấn luyện lại phiên bản thiếu một thành phần và so với bản đầy đủ. Nếu Full > Baseline, chưa thể nói context là nguyên nhân: phải so Baseline, +Context, +Refiner, Full.\n- **Đối chứng khớp tham số (A7)** tách tác dụng 'có thêm tham số' khỏi 'thiết kế tốt hơn'.\n- Các biến thể này **huấn luyện sau khi khóa** và chỉ dùng để *giải thích*; không được dùng để đổi lại cấu hình Ours.",
        TN3_INPUT, "`ablation_results.csv`, `ablation_applicability.csv`, `runs/`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN3_2_Ablation", "brats_tn3_2_ablation", need_gpu=True)
    c.append(code(TN3_COMMON + eval_helpers()))
    c.append(md("## 1. Dựng A0–A10 từ cấu hình Ours đã khóa"))
    c.append(code(r'''
O = LOCKDOC["config"]; BASEF = dict(patch=(P, P, P), max_steps=FULL_STEPS, val_every=BASE["val_every"], grad_accum=BASE["grad_accum"], base_filters=BASE["base_filters"], amp=BASE["amp"], final_locked_eval=True)
def mk(aid, seed=11, **over):
    d = dict(backbone=O["backbone"], context=O.get("context", "C0"), context_kwargs=O.get("context_kwargs", {}), refiner=O.get("refiner", "R0"), fusion=O.get("fusion", "F0"), guidance=O.get("guidance", "M8"), **O.get("refiner_kwargs", {}))
    d.update(over); return ExperimentConfig(exp_id=aid, seed=seed, **BASEF, **d)
has_ctx = O.get("context", "C0") != "C0"; has_ref = O.get("refiner", "R0") not in ("R0", "R1"); has_bl = O.get("refiner") == "R1"; has_unc = O.get("refiner") in ("R4", "R5", "R6"); has_gate = O.get("refiner") in ("R3", "R4", "R5", "R6")
SECOND = "B2"      # backbone thứ hai cho A10 (đổi nếu bạn đã khóa backbone khác)
ROWS = [("A0", "Backbone baseline", mk("A0", context="C0", refiner="R0", context_kwargs={}), True, ""),
        ("A1", "Backbone + context", mk("A1", refiner="R0"), has_ctx, "Ours không có context"),
        ("A2", "Backbone + refiner", mk("A2", context="C0", context_kwargs={}), has_ref or has_bl, "Ours không có refiner"),
        ("A3", "Full method", mk("A3"), True, ""),
        ("A4", "Bỏ MRI guidance (M0)", mk("A4", guidance="M0"), has_ref and O.get("guidance", "M8") != "M0", "Ours không dùng refiner/guidance"),
        ("A5", "Bỏ uncertainty/score (gate none)", mk("A5", refiner="R2"), has_unc, "Ours không dùng uncertainty"),
        ("A6", "Không gate, dense refinement (R2)", mk("A6", refiner="R2"), has_gate, "Ours không có gate"),
        ("A7", "Context -> CNN khớp tham số", None, has_ctx, "Ours không có context"),
        ("A8", "Fusion -> early concat (F0)", mk("A8", fusion="F0"), has_ref and O.get("fusion", "F0") != "F0", "Ours đã dùng F0 hoặc không refiner"),
        ("A9", "Bỏ boundary loss", mk("A9", refiner="R0"), has_bl, "Ours không dùng boundary loss"),
        ("A10", f"Full trên backbone thứ hai ({SECOND})", mk("A10", backbone=SECOND, context="C0", context_kwargs={}), O["backbone"] != SECOND, "cần backbone thứ hai; context chỉ có cho B1")]
if has_ctx:
    ch = BASE["base_filters"] * 2 ** 4; tgt = C.n_params(C.build_context(O["context"], ch, **O.get("context_kwargs", {})))
    ROWS[7] = ("A7", "Context -> CNN khớp tham số", mk("A7", context="CM", context_kwargs={"target_params": tgt}), True, "")
APP = pd.DataFrame([{"id": i, "description": d, "applicable": bool(a), "reason_if_dropped": "" if a else r, "tag": (c.tag() if (a and c) else "")} for i, d, c, a, r in ROWS]); APP.to_csv(OUT / "ablation_applicability.csv", index=False); print(APP.to_string(index=False))
CFGS = [c for i, d, c, a, r in ROWS if a and c]
CHECKS.add("A0, A3 (baseline và full) có trong ablation", "đủ", [i for i, d, c, a, r in ROWS if a][:4], True)
'''))
    c.append(md("## 2. Huấn luyện (tuần tự, resume) và đánh giá trên Test\nMỗi run dùng cùng ngân sách đầy đủ như Ours. `final_locked_eval=True` cho phép đánh giá Test vì các biến thể này **không** được dùng để chọn lại cấu hình."))
    c.append(code(r'''
pending = pending_cfgs(CFGS); print(f"{len(CFGS)} cấu hình | còn {len(pending)}")
if STEP_S: print(f"≈ {E.gpu_hours_estimate(STEP_S, FULL_STEPS, len(pending)):.1f} GPU-giờ (số học từ step time đo ở E2)")
RES = runner.run_grid(pending[:MAX_RUNS_THIS_SESSION], SPLIT_CSV, NPZ_DIR, RUNS, RESULTS, device=DEVICE, eval_split="test")
ALL = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
if len(ALL):
    AB = ALL.merge(APP[["tag", "id", "description"]], left_on="run", right_on="tag", how="left"); AB.to_csv(OUT / "ablation_results.csv", index=False)
    print(AB[[c for c in ["id", "description", "status", "mdice", "dice_ET", "dice_TC", "dice_WT", "mhd95", "n_params", "reason"] if c in AB]].round(4).to_string(index=False))
n_done = int((ALL.status == "completed").sum()) if len(ALL) else 0
CHECKS.add("mọi hàng áp dụng đã chạy hoặc NOT_RUN có lý do", len(CFGS), n_done + (int((ALL.status == "NOT_RUN").sum()) if len(ALL) else 0), n_done + (int((ALL.status == "NOT_RUN").sum()) if len(ALL) else 0) == len(CFGS))
'''))
    c.append(code(FINAL))
    c += footer("1. Gửi `ablation_results.csv`, `ablation_applicability.csv`.\n2. Đọc theo cặp A0→A1→A2→A3 và A3 vs A7 để kết luận đóng góp từng thành phần; một lần chạy (seed 11) **chưa đủ** để kết luận — TN4 sẽ kiểm tra nhiều seed.\n3. Phiên sau: đặt `RESUME_DIR` để tiếp tục các run còn lại.")
    return c


# ======================================================================= 14 robustness
def nb14():
    c = header("BRATS_TN3_3_Robustness_and_Missing_Modality",
        "Hai phần **tách bạch**: (A) *inference stress test* — checkpoint đã huấn luyện đủ 4 chuỗi, rồi đầu vào bị nhiễu Gaussian (σ 0.1/0.2), mờ (σ 1/2 voxel), bias field (nhẹ/mạnh) hoặc thiếu một chuỗi (zero); (B) *modality ablation khi huấn luyện* — huấn luyện lại với một chuỗi bị loại.",
        "- **Stress test** cho biết mô hình *mong manh* ra sao; **không** chứng minh giải quyết bài toán thiếu MRI. Zero một modality sau Z-score chỉ là mô phỏng.\n- **Retrain khi thiếu modality** trả lời câu hỏi khác: nếu từ đầu chỉ có 3 chuỗi thì mô hình đạt gì?\n- Hàm biến đổi dùng seed cố định nên tái lập; nền (background) giữ nguyên bằng 0.",
        TN3_INPUT, "`robustness_stress.csv`, `robustness_stress_summary.csv`, `robustness_subset_ids.json`, `robustness_retrain.csv` (nếu chạy phần B), `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN3_3_Robustness_and_Missing_Modality", "brats_tn3_3_robustness", need_gpu=True)
    c.append(code(TN3_COMMON + eval_helpers()))
    c.append(md("## 1. Phần A — Inference stress test trên Test (checkpoint khóa, không huấn luyện lại)\n"
                "Mỗi lần stress = 1 lượt suy luận toàn bộ ca → rất tốn thời gian. `SUBSET_N` mặc định 40 ca (chọn ngẫu nhiên cố định seed 42, **ID được lưu**); đặt `None` để chạy đủ 126 ca."))
    c.append(code(r'''
from brats_core import robustness as RB
SUBSET_N = 40; MODELS = [m for m in ("S18", "S01") if m in LOCKDOC["checkpoints"]]
ids = TEST_IDS if SUBSET_N is None else sorted(np.random.default_rng(42).choice(TEST_IDS, SUBSET_N, replace=False).tolist())
(OUT / "robustness_subset_ids.json").write_text(json.dumps(ids))
rows = []
for sid in MODELS:
    model, cfg = load_locked(sid)
    for name in ["clean"] + list(RB.STRESS):
        tf = None if name == "clean" else (lambda im, fg, n=name: RB.apply_stress(n, im, fg, seed=0))
        df, _ = eval_test(model, cfg, ids, transform=tf); df.insert(0, "model_id", sid); df.insert(1, "stress", name); rows.append(df)
R = pd.concat(rows, ignore_index=True); R.to_csv(OUT / "robustness_stress.csv", index=False)
S = R.groupby(["model_id", "stress"])[["mdice", "dice_ET", "dice_TC", "dice_WT", "mhd95"]].mean().round(4); S.to_csv(OUT / "robustness_stress_summary.csv"); print(S.to_string())
clean = S.xs("clean", level="stress")["mdice"]; drop = (S["mdice"] - S.index.get_level_values(0).map(clean)).unstack()
print("\nΔmDice so với clean:"); print(drop.round(3).to_string())
CHECKS.add("mỗi stress áp dụng cho cùng tập ca", len(ids), R.groupby("stress").case_id.nunique().unique().tolist(), R.groupby("stress").case_id.nunique().nunique() == 1)
CHECKS.add("stress đã chạy xong (≥1 mô hình)", ">0", len(MODELS), len(MODELS) > 0)
'''))
    c.append(md("## 2. Phần B — Retrain khi **loại** một chuỗi MRI (tùy chọn, rất tốn GPU)\nĐặt `RUN_PART_B = True` để huấn luyện Ours với từng chuỗi bị loại (zero từ dữ liệu huấn luyện đến suy luận). Đây là *modality ablation khi huấn luyện*, khác phần A."))
    c.append(code(r'''
RUN_PART_B = False
O = LOCKDOC["config"]
def mk(zc):
    d = dict(backbone=O["backbone"], context=O.get("context", "C0"), context_kwargs=O.get("context_kwargs", {}), refiner=O.get("refiner", "R0"), fusion=O.get("fusion", "F0"), guidance=O.get("guidance", "M8"), **O.get("refiner_kwargs", {}))
    return ExperimentConfig(exp_id="TN3_3B", seed=11, patch=(P, P, P), max_steps=FULL_STEPS, val_every=BASE["val_every"], base_filters=BASE["base_filters"], amp=BASE["amp"], final_locked_eval=True, zero_channels=zc, **d)
CFGS = [mk(zc) for zc in [(0,), (1,), (2,), (3,)]]
if RUN_PART_B:
    pend = pending_cfgs(CFGS); runner.run_grid(pend[:MAX_RUNS_THIS_SESSION], SPLIT_CSV, NPZ_DIR, RUNS, RESULTS, device=DEVICE, eval_split="test")
if RESULTS.exists():
    RB_ = pd.read_csv(RESULTS); RB_.to_csv(OUT / "robustness_retrain.csv", index=False); print(RB_[[c for c in ["run", "status", "mdice", "dice_ET", "dice_TC", "dice_WT", "mhd95"] if c in RB_]].round(4).to_string(index=False))
else:
    print("Phần B chưa chạy (RUN_PART_B=False). Không có số để báo cáo.")
CHECKS.add("phần B (retrain thiếu modality) đã chạy", "tùy chọn", RESULTS.exists(), True, critical=False)
'''))
    c.append(code(FINAL))
    c += footer("1. Gửi `robustness_stress_summary.csv` (+ `robustness_retrain.csv` nếu có).\n2. Khi viết paper: gọi phần A là *inference stress test*, phần B là *modality ablation by retraining*; **không** tuyên bố mô hình 'robust với thiếu modality tổng quát'.")
    return c


# ======================================================================= 15 external
def nb15():
    c = header("BRATS_TN3_4_External_Testing — BraTS-Africa / UCSF-PDGM",
        "Đánh giá checkpoint đã khóa trên dataset độc lập **không huấn luyện lại, không chỉnh ngưỡng theo nhãn external**. Trước khi đánh giá: kiểm tra đủ 4 chuỗi + nhãn, tương thích nhãn, tiêu chí trước điều trị, **loại trùng với BraTS**.",
        "- **External validation** đo khả năng tổng quát hóa sang bệnh viện/máy chụp/quần thể khác.\n- **Nhãn có thể khác quy ước** (BraTS 2021: ET=4; nhiều dataset mới: ET=3). Notebook *không đoán*: nếu nhãn lạ thì dừng.\n- **Trùng dữ liệu**: nhiều dataset công khai chứa lại ca BraTS; phải loại bằng hash nội dung để tránh leakage.\n- Số ca sau lọc chỉ được công bố **sau khi có manifest** trong output của notebook này.",
        COMMON_INPUT_SRC + "- Dataset external đã Add Input (BraTS-Africa và/hoặc UCSF-PDGM) — *bạn phải tự xác minh giấy phép & cách tải*.\n- `final_model.json` + checkpoint; `content_hashes.csv` của BraTS 2021 (từ notebook 01, nên chạy `RUN_CONTENT_HASH=True`).\n- GPU T4.",
        "`external_manifest.csv`, `external_exclusions.csv`, `external_results.csv`, `external_summary.csv`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN3_4_External_Testing", "brats_tn3_4_external", need_gpu=True)
    c.append(code(TN3_COMMON.split("TEST_IDS =")[0] + LOAD_HELPER))
    c.append(md("## 1. Cấu hình dataset (điền sau khi xem cấu trúc thư mục thật)"))
    c.append(code(r'''
from brats_core import external, spatial
DATASETS = {   # tên -> (thư mục gốc, scheme tên file, scheme nhãn). KIỂM TRA bằng mắt trước khi chạy.
    # "BraTS-Africa": ("/kaggle/input/brats-africa", "brats2023_like", "et_is_3"),
    # "UCSF-PDGM":    ("/kaggle/input/ucsf-pdgm",    "ucsf_pdgm_like", "et_is_3"),
}
INCLUSION = {"BraTS-Africa": {"pre_treatment_only": None, "four_modalities": None, "label_scheme_verified": None},       # None = CHƯA xác minh -> notebook sẽ FAIL
             "UCSF-PDGM": {"pre_treatment_only": None, "four_modalities": None, "label_scheme_verified": None}}
print("Dataset đã cấu hình:", list(DATASETS) or "CHƯA CÓ (điền DATASETS)")
CHECKS.add("có ít nhất 1 dataset external cấu hình", ">=1", len(DATASETS), len(DATASETS) >= 1)
'''))
    c.append(md("## 2. Manifest, đủ modality, loại trùng BraTS"))
    c.append(code(r'''
import nibabel as nib, hashlib
bh = find_one("content_hashes.csv", roots=("/kaggle/input",), required=False)
BRATS_T1CE = set(pd.read_csv(bh).query("component == 't1ce'").sha256) if bh else None
man_all, excl_all = [], []
for name, (root, fscheme, lscheme) in DATASETS.items():
    m = external.build_external_manifest(root, fscheme); m.insert(0, "dataset", name); m["label_scheme"] = lscheme
    inc = INCLUSION.get(name, {}); CHECKS.add(f"{name}: tiêu chí trước điều trị/4 chuỗi/nhãn đã được XÁC MINH thủ công", "True", inc, all(v is True for v in inc.values()))
    CHECKS.add(f"{name}: mọi ca đủ 4 chuỗi + SEG", "100%", f"{int(m.complete.sum())}/{len(m)}", bool(m.complete.all()), critical=False)
    m = m[m.complete].copy(); hashes = {}
    for _, r in m.iterrows():
        a = np.ascontiguousarray(np.asarray(nib.load(r["t1ce"]).dataobj)); h = hashlib.sha256(a.tobytes()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); hashes[r["case_id"]] = h.hexdigest()
    if BRATS_T1CE is None:
        excl = []; print(name, ": KHÔNG có hash BraTS -> chưa kiểm tra trùng")
    else:
        m, excl = external.exclude_overlap_with_brats(m, hashes, BRATS_T1CE)
    CHECKS.add(f"{name}: đã kiểm tra & loại trùng với BraTS 2021", "có hash BraTS", BRATS_T1CE is not None, BRATS_T1CE is not None)
    man_all.append(m); excl_all += [{"dataset": name, "case_id": c, "reason": "T1ce trùng BraTS 2021"} for c in excl]
MAN = pd.concat(man_all, ignore_index=True) if man_all else pd.DataFrame(); MAN.to_csv(OUT / "external_manifest.csv", index=False); pd.DataFrame(excl_all).to_csv(OUT / "external_exclusions.csv", index=False)
print(MAN.groupby("dataset").size().to_string() if len(MAN) else "chưa có ca nào")
'''))
    c.append(md("## 3. Đánh giá checkpoint đã khóa (không huấn luyện lại, không điều chỉnh gì)"))
    c.append(code(r'''
from brats_core import metrics, inference
from brats_core.constants import MODALITIES
model, cfg = load_locked("S18"); rows = []
fwd = lambda x: (lambda o: o["final"] if isinstance(o, dict) else o)(model(x))
for _, r in MAN.iterrows():
    nii = {k: nib.load(r[k]) for k in MODALITIES + ["seg"]}
    seg_native = np.asarray(nii["seg"].dataobj); seg_native = external.map_external_labels(seg_native.astype(np.int64), r["label_scheme"])        # -> contiguous 0..3; dừng nếu nhãn lạ
    nii["seg"] = nib.Nifti1Image(np.array([0, 1, 2, 4])[seg_native].astype(np.uint8), nii["seg"].affine)      # preprocess_case nhận nhãn BraTS gốc 0/1/2/4
    img, seg, fg, meta = spatial.preprocess_case(nii)
    probs = inference.sliding_window_probs(fwd, img, cfg.patch, device=DEVICE, amp=cfg.amp); pred = probs.argmax(0).numpy().astype(np.uint8)
    res = metrics.evaluate_case(pred, seg, tuple(meta["canonical_spacing_mm"])); res.update(dataset=r["dataset"], case_id=r["case_id"], gt_et_vox=int((seg == 3).sum())); rows.append(res)
EXT = pd.DataFrame(rows); EXT.to_csv(OUT / "external_results.csv", index=False)
if len(EXT):
    S = EXT.groupby("dataset").agg(N=("case_id", "count"), dice_ET=("dice_ET", "mean"), dice_TC=("dice_TC", "mean"), dice_WT=("dice_WT", "mean"), mhd95=("mhd95", "mean"), nsd1_ET=("nsd1_ET", "mean")).round(4); S.to_csv(OUT / "external_summary.csv"); print(S.to_string())
CHECKS.add("đã đánh giá ≥1 ca external", ">0", len(EXT), len(EXT) > 0)
CHECKS.add("không huấn luyện lại / không chỉnh ngưỡng theo nhãn external", "đúng", "notebook không có bước huấn luyện", True)
'''))
    c.append(code(FINAL))
    c += footer("1. Gửi `external_manifest.csv`, `external_exclusions.csv`, `external_summary.csv`.\n2. Trong paper nêu rõ: protocol/nhãn khác BraTS (nếu có), số ca sau lọc *theo manifest*, số ca bị loại vì trùng; chỉ coi là external khi đã loại trùng thành công.")
    return c


# ======================================================================= 16 additional metrics + compute
def nb16():
    c = header("BRATS_TN3_5_Additional_Metrics_and_Compute",
        "Bổ sung các nhóm chỉ số ngoài Dice: calibration (NLL, Brier, ECE), phát hiện lỗi (AUROC/AUPRC, risk–coverage/AURC), lesion sensitivity/precision, FP volume, volume error; và **chi phí tính toán đo thật**: Params, FLOPs, VRAM đỉnh, GPU-giờ, giây/ca (warm-up 5, trung vị + IQR).",
        "- **Không chỉ báo cáo Dice**: Dice cao vẫn có thể có biên sai hoặc xác suất kém tin cậy.\n- **Đơn vị thống kê là bệnh nhân**: mọi metric tính theo ca rồi mới tổng hợp.\n- **Chi phí**: FLOPs/patch × số patch của sliding window; VRAM đỉnh đo trong suy luận; thời gian có warm-up để loại bỏ khởi tạo CUDA.",
        TN3_INPUT, "`additional_metrics_per_case.csv`, `additional_metrics_summary.csv`, `computational_cost.csv`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN3_5_Additional_Metrics_and_Compute", "brats_tn3_5_metrics_compute", need_gpu=True)
    c.append(code(TN3_COMMON + eval_helpers()))
    c.append(md("## 1. Metric bổ sung theo bệnh nhân (Ours và baseline mạnh nhất)"))
    c.append(code(r'''
from brats_core.data import load_case
from brats_core import inference, spatial
MODELS = [m for m in ("S18", "S01") if m in LOCKDOC["checkpoints"]]; N_CASES = 40
ids = sorted(np.random.default_rng(42).choice(TEST_IDS, min(N_CASES, len(TEST_IDS)), replace=False).tolist()); (OUT / "subset_ids.json").write_text(json.dumps(ids))
rows = []
for sid in MODELS:
    model, cfg = load_locked(sid)
    for cid in ids:
        img, seg, fg = load_case(NPZ_DIR / f"{cid}.npz")
        out = analysis.uncertainty_suite(model, img, seg, fg, cfg.patch, DEVICE, kinds=("U1", "U2"))
        from brats_core.metrics import evaluate_case
        ev = evaluate_case(out["pred"], seg); r = {"model_id": sid, "case_id": cid, **{f"cal_{k}": v for k, v in out["calibration"].items()}}
        for k, v in out["scores"].items(): r.update({f"{k}_{m}": x for m, x in v.items()})
        r.update({k: ev[k] for k in ev if k.startswith(("lesion_", "fp_ml", "vol_err", "has_fp", "assd", "nsd"))}); rows.append(r)
AM = pd.DataFrame(rows); AM.to_csv(OUT / "additional_metrics_per_case.csv", index=False)
keep = [c for c in AM if c not in ("model_id", "case_id") and AM[c].dtype != object]
SUMM = AM.groupby("model_id")[keep].agg(["mean", "std"]).round(4); SUMM.to_csv(OUT / "additional_metrics_summary.csv"); print(SUMM.T.head(40).to_string())
CHECKS.add("metric theo bệnh nhân (đơn vị = ca)", "một dòng/ca/mô hình", len(AM), len(AM) == len(ids) * len(MODELS))
'''))
    c.append(md("## 2. Chi phí tính toán đo thật"))
    c.append(code(r'''
import statistics
crop_shapes = [tuple(spatial.load_meta(META_DIR / f"{i}.json")["crop_shape"]) for i in ids]; med_shape = tuple(int(np.median([s[a] for s in crop_shapes])) for a in range(3))
cost = []
for sid in MODELS:
    model, cfg = load_locked(sid); npatch = profiling.n_patches_sliding(med_shape, cfg.patch)
    f = profiling.count_flops(model, cfg.patch) / 1e9
    img, seg, fg = load_case(NPZ_DIR / f"{ids[0]}.npz"); fwd = lambda x: (lambda o: o["final"] if isinstance(o, dict) else o)(model(x))
    run = lambda: inference.sliding_window_probs(fwd, img, cfg.patch, device=DEVICE, amp=cfg.amp)
    vr = profiling.peak_vram_gb(run, DEVICE) if DEVICE == "cuda" else None; tm = profiling.time_fn(run, n=5, warmup=2)
    ck = Path(LOCKDOC["checkpoints"][sid]["path"]); rr = list(Path("/kaggle/input").rglob("run_record.json")); gh = None
    for rp in rr:
        if rp.parent.name == ck.parent.name: gh = json.loads(rp.read_text()).get("runtime_s")
    cost.append({"id": sid, "params_M": C.n_params(model) / 1e6, "GFLOPs_per_patch": f, "patches_per_median_case": npatch, "GFLOPs_per_case": f * npatch, "peak_vram_GB_inference": vr,
                 "sec_per_case_median": tm["median_s"], "sec_per_case_q25": tm["q25_s"], "sec_per_case_q75": tm["q75_s"], "train_gpu_hours": (gh / 3600 if gh else None), "median_crop_shape": med_shape})
COST_ = pd.DataFrame(cost); COST_.to_csv(OUT / "computational_cost.csv", index=False); print(COST_.round(3).to_string(index=False))
CHECKS.add("params, FLOPs, VRAM, thời gian đều đo được", "không NaN", COST_[["params_M", "GFLOPs_per_patch", "sec_per_case_median"]].notna().all().all(), bool(COST_[["params_M", "GFLOPs_per_patch", "sec_per_case_median"]].notna().all().all()))
CHECKS.add("train_gpu_hours có (từ run_record.json)", "có", COST_.train_gpu_hours.notna().tolist(), bool(COST_.train_gpu_hours.notna().all()), critical=False)
'''))
    c.append(code(FINAL))
    c += footer("1. Gửi `additional_metrics_summary.csv`, `computational_cost.csv`.\n2. Khi viết bảng Efficiency (Table 10) ghi rõ: FLOPs đo bằng `torch.utils.flop_counter` trên 1 patch; thời gian đo trên GPU nào, batch, AMP, có warm-up.")
    return c


# ======================================================================= 17 TN4
def nb17():
    c = header("BRATS_TN4_MultiSeed_Statistics — độ ổn định và kiểm định thống kê",
        "Huấn luyện **Ours** và **baseline mạnh nhất** với các seed **11, 23, 47, 71, 89** (mở rộng tới 30 seed nếu đủ nguồn lực), rồi phân tích ghép cặp theo **bệnh nhân**: trung bình qua seed trên từng bệnh nhân → Δ = Ours − Baseline → bootstrap bệnh nhân (CI 95%) → Wilcoxon signed-rank → hiệu chỉnh Holm.",
        "- **Vì sao nhiều seed**: kết quả deep learning dao động do khởi tạo, thứ tự patch, augmentation. Một seed tốt chưa chứng minh gì.\n- **Đơn vị độc lập = bệnh nhân** (không phải voxel, không phải seed×bệnh nhân). Seed chỉ để *lấy trung bình trong từng bệnh nhân*; CI qua seed không phải bằng chứng tổng quát hóa.\n"
        "- **Không** thay nhiều lần suy luận của cùng một checkpoint cho nhiều lần huấn luyện độc lập.\n- **Hai endpoint chính (khóa trước khi mở Test)**: mDSC và NSD ET (tolerance **1 mm** — giả định ghi ở `OPEN_QUESTIONS.md` Q6) trên bệnh nhân **có** nhãn ET. HD95, từng vùng, calibration là bổ sung.",
        TN3_INPUT, "`seed_results.csv`, `patient_level_results.csv`, `bootstrap_ci.csv`, `statistical_tests.csv`, `effect_sizes.csv`, `endpoints_locked.json`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN4_MultiSeed_Statistics", "brats_tn4_stats", need_gpu=True)
    c.append(code(TN3_COMMON + eval_helpers()))
    c.append(md("## 1. Khóa endpoint chính và danh sách mô hình/seed\nGhi `endpoints_locked.json` **trước** khi chạy Test; file này có timestamp và SHA256."))
    c.append(code(r'''
from brats_core.constants import SEEDS_MAIN
from brats_core import stats
PRIMARY = {"endpoint_1": "mdice (all test patients)", "endpoint_2": "nsd1_ET (patients with GT ET present)", "nsd_tolerance_mm": 1, "secondary": ["mhd95", "dice_ET", "dice_TC", "dice_WT"],
           "unit": "patient", "multiple_comparison": "Holm", "bootstrap_B": 10000, "seeds": list(SEEDS_MAIN)}
(OUT / "endpoints_locked.json").write_text(json.dumps({**PRIMARY, "locked_utc": __import__("datetime").datetime.utcnow().isoformat()}, indent=2))
O = LOCKDOC["config"]
def mk(tag_id, seed, **over):
    d = dict(backbone=O["backbone"], context=O.get("context", "C0"), context_kwargs=O.get("context_kwargs", {}), refiner=O.get("refiner", "R0"), fusion=O.get("fusion", "F0"), guidance=O.get("guidance", "M8"), **O.get("refiner_kwargs", {}))
    d.update(over); return ExperimentConfig(exp_id=tag_id, seed=seed, patch=(P, P, P), max_steps=FULL_STEPS, val_every=BASE["val_every"], base_filters=BASE["base_filters"], amp=BASE["amp"], final_locked_eval=True, **d)
BASELINE = LOCKDOC.get("baseline_config") or {"backbone": O["backbone"], "context": "C0", "refiner": "R0"}
CFGS = [mk("TN4_Ours", s) for s in SEEDS_MAIN] + [mk("TN4_Base", s, context=BASELINE["context"], context_kwargs={}, refiner=BASELINE["refiner"], backbone=BASELINE["backbone"]) for s in SEEDS_MAIN]
print(len(CFGS), "run (5 seed x 2 mô hình)")
'''))
    c.append(md("## 2. Huấn luyện các seed còn thiếu (resume) — mỗi phiên tối đa `MAX_RUNS_THIS_SESSION`"))
    c.append(code(r'''
pending = pending_cfgs(CFGS); print(f"còn {len(pending)} run")
if STEP_S: print(f"≈ {E.gpu_hours_estimate(STEP_S, FULL_STEPS, len(pending)):.1f} GPU-giờ (số học từ step time đo ở E2)")
runner.run_grid(pending[:MAX_RUNS_THIS_SESSION], SPLIT_CSV, NPZ_DIR, RUNS, RESULTS, device=DEVICE, eval_split="test")
'''))
    c.append(md("## 3. Phân tích thống kê ghép cặp theo bệnh nhân"))
    c.append(code(r'''
frames = []
for pp in RUNS.glob("TN4_*/per_patient_test.csv"):
    d = pd.read_csv(pp); d["model"] = "Ours" if "TN4_Ours" in pp.parent.name else "Base"; frames.append(d)
PL = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
if len(PL):
    PL = PL.merge(SPLIT_DF[["case_id", "vox_et"]], on="case_id"); PL.to_csv(OUT / "patient_level_results.csv", index=False)
    seeds_per_model = PL.groupby("model").seed.nunique().to_dict(); print("số seed mỗi mô hình:", seeds_per_model)
    seed_tab = PL.groupby(["model", "seed"])[["mdice", "dice_ET", "dice_TC", "dice_WT", "mhd95", "nsd1_ET"]].mean().round(4); seed_tab.to_csv(OUT / "seed_results.csv"); print(seed_tab.to_string())
    print("\nMean ± SD qua seed:"); print(seed_tab.groupby("model").agg(["mean", "std"]).round(4).T.to_string())
    r1 = stats.compare_models(PL, "Ours", ["Base"], ["mdice"], n_boot=10000)
    PET = PL[PL.vox_et > 0]; r2 = stats.compare_models(PET, "Ours", ["Base"], ["nsd1_ET"], n_boot=10000)
    prim = pd.concat([r1, r2], ignore_index=True); prim["p_holm"], prim["reject_holm_0.05"] = stats.holm(prim.p_wilcoxon.to_numpy())
    sec = stats.compare_models(PL, "Ours", ["Base"], ["mhd95", "dice_ET", "dice_TC", "dice_WT"], n_boot=10000)
    allt = pd.concat([prim.assign(kind="primary"), sec.assign(kind="secondary")], ignore_index=True)
    allt[["kind", "metric", "n_patients", "mean_delta", "ci95_lo", "ci95_hi"]].to_csv(OUT / "bootstrap_ci.csv", index=False)
    allt[["kind", "metric", "p_wilcoxon", "p_holm", "reject_holm_0.05"]].to_csv(OUT / "statistical_tests.csv", index=False); allt[["kind", "metric", "cohen_dz", "rank_biserial"]].to_csv(OUT / "effect_sizes.csv", index=False)
    print(allt.round(4).to_string(index=False))
    CHECKS.add("≥5 seed cho cả hai mô hình", "5", seeds_per_model, all(v >= 5 for v in seeds_per_model.values()) and len(seeds_per_model) == 2)
    CHECKS.add("đơn vị thống kê = bệnh nhân", "n_patients = 126 (mdice)", int(r1.n_patients.iloc[0]), int(r1.n_patients.iloc[0]) == 126)
    CHECKS.add("NSD ET chỉ trên ca có ET trong GT", "loại ca ET rỗng", int(r2.n_patients.iloc[0]), int(r2.n_patients.iloc[0]) == int((SPLIT_DF[SPLIT_DF.case_id.isin(TEST_IDS)].has_et == 1).sum()))
else:
    CHECKS.add("có dữ liệu per-patient từ các seed", ">0 run", 0, False)
'''))
    c.append(code(FINAL))
    c += footer("1. Phiên sau: đặt `RESUME_DIR` đến output phiên trước để tiếp tục các seed còn thiếu (10 run tổng cộng).\n2. Báo cáo: mean±SD qua seed, Δ Ours−Base với CI 95% theo bệnh nhân, p Holm, effect size. Nếu có nhiều scan/người, bootstrap theo người (BraTS 2021: xác nhận trong `OPEN_QUESTIONS.md` Q9).\n3. Mở rộng lên 30 seed chỉ khi còn GPU-giờ đã **đo**.")
    return c


# ======================================================================= 18 TN5
def nb18():
    c = header("BRATS_TN5_XAI_and_Error_Analysis",
        "Trả lời *tại sao mô hình dự đoán như vậy và hay sai ở đâu*: X1 bản đồ dự đoán thô/cuối, uncertainty, gate, residual; X2 Integrated Gradients + 3D Grad-CAM; X3 occlusion; X4 liên hệ uncertainty–lỗi; X5 phân tích biên và hiệu chỉnh; X6 PCA/UMAP (tùy chọn). Chọn **cả ca thành công lẫn thất bại**.",
        "- **Grad-CAM / IG / Occlusion** cho biết *vùng đầu vào ảnh hưởng đến điểm số* của một vùng (ET/TC/WT). Chúng là công cụ **mô tả**, không chứng minh cơ chế sinh học.\n- **Integrated Gradients** có độ đầy đủ (*completeness*): tổng thuộc tính ≈ chênh lệch điểm; notebook **báo cáo khoảng sai lệch**. Mạng dùng InstanceNorm có thể làm khoảng này lớn — khi đó hãy nêu rõ.\n"
        "- **Chọn ca**: 3 cải thiện nhiều nhất, 3 suy giảm nhiều nhất, 3 trung vị, 3 ET nhỏ/rỗng — *không cherry-pick*.\n- Không đưa kết luận lâm sàng/sinh học nếu chưa có chuyên gia y tế xác nhận.",
        TN3_INPUT + "\n- `benchmark_per_patient.csv` (từ notebook 12) để chọn ca.", "`case_selection.csv`, `case_studies/*.png`, `xai_numeric_summary.csv`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN5_XAI_and_Error_Analysis", "brats_tn5_xai", need_gpu=True)
    c.append(code(TN3_COMMON + eval_helpers()))
    c.append(md("## 1. Chọn ca từ kết quả Test (Ours vs baseline)"))
    c.append(code(r'''
pp = pd.read_csv(find_one("benchmark_per_patient.csv", roots=("/kaggle/input",)))
a = pp[pp.model_id == "S18"].set_index("case_id"); b = pp[pp.model_id == "S01"].set_index("case_id"); common = a.index.intersection(b.index)
D = (a.loc[common, "mdice"] - b.loc[common, "mdice"]).sort_values()
et = SPLIT_DF.set_index("case_id").vox_et.loc[common]; small_et = et[(et == 0) | (et <= et[et > 0].quantile(0.25))].index.tolist()
mid = len(D) // 2
SEL = {"best_improvement": D.index[-3:].tolist(), "worst_degradation": D.index[:3].tolist(), "median": D.index[mid - 1:mid + 2].tolist(), "small_or_empty_ET": sorted(small_et, key=lambda c: et[c])[:3]}
CS = pd.DataFrame([{"group": g, "case_id": c, "delta_mdice": float(D[c]), "gt_et_vox": int(et[c])} for g, ids_ in SEL.items() for c in ids_]); CS.to_csv(OUT / "case_selection.csv", index=False); print(CS.to_string(index=False))
CHECKS.add("có cả ca cải thiện lẫn ca suy giảm", "có", sorted(CS.group.unique()), {"best_improvement", "worst_degradation"} <= set(CS.group))
CHECKS.add("12 ca (4 nhóm x 3)", 12, len(CS), len(CS) == 12, critical=False)
'''))
    c.append(md("## 2. X1–X5 trên patch quanh u của từng ca\nMỗi ca: patch 96³ tâm tại trọng tâm u (nếu u rỗng, tâm não). Hình: lát cắt qua tâm của GT, dự đoán thô, dự đoán cuối, entropy, gate, residual, IG, Grad-CAM, occlusion."))
    c.append(code(r'''
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from brats_core import xai, data as D_
from brats_core.uncertainty import entropy_uncertainty
(OUT / "case_studies").mkdir(exist_ok=True)
model, cfg = load_locked("S18"); model.eval(); PATCH = cfg.patch; rows = []
def centre(seg, fg):
    pts = np.argwhere(seg > 0) if (seg > 0).any() else np.argwhere(fg > 0); return pts.mean(0).astype(int)
for _, r in CS.iterrows():
    img, seg, fg = D_.load_case(NPZ_DIR / f"{r.case_id}.npz"); st = D_._window(centre(seg, fg), PATCH, seg.shape)
    xi, yi = D_.extract_patch(img, st, PATCH), D_.extract_patch(seg, st, PATCH); x = torch.from_numpy(xi)[None].to(DEVICE)
    with torch.no_grad(): out = model(x)
    coarse = out["coarse"].argmax(1)[0].cpu().numpy() if isinstance(out, dict) else out.argmax(1)[0].cpu().numpy(); final = out["final"].argmax(1)[0].cpu().numpy() if isinstance(out, dict) else coarse
    ent = entropy_uncertainty(torch.softmax((out["final"] if isinstance(out, dict) else out).float(), 1))[0].cpu().numpy()
    region = "ET" if (yi == 3).any() else "WT"
    xg = x.clone().requires_grad_(False); attr, gap = xai.integrated_gradients(model, xg, region, steps=16)
    layer = model.backbone.bott if hasattr(model, "backbone") else model.bott; cam = xai.gradcam3d(model, x, layer, region)[0, 0].cpu().numpy()
    occ, base = xai.occlusion_sensitivity(model, x, region, block=24, stride=24)
    z = int(np.clip(np.argwhere(yi > 0)[:, 2].mean() if (yi > 0).any() else PATCH[2] // 2, 0, PATCH[2] - 1))
    panels = [("T1ce", xi[1][:, :, z]), ("GT", yi[:, :, z]), ("coarse", coarse[:, :, z]), ("final", final[:, :, z]), ("error(final≠GT)", (final != yi)[:, :, z]), ("entropy", ent[:, :, z]),
              ("gate", out["gate"][0, 0].cpu().numpy()[:, :, z] if isinstance(out, dict) and "gate" in out else np.zeros(PATCH[:2])), ("|IG| (T1ce)", np.abs(attr[0, 1].cpu().numpy())[:, :, z]), ("Grad-CAM", cam[:, :, z])]
    fig, ax = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3));
    for a_, (t, im) in zip(ax, panels): a_.imshow(np.rot90(im), cmap="gray" if t == "T1ce" else "viridis"); a_.set_title(t, fontsize=8); a_.axis("off")
    fig.suptitle(f"{r.group} | {r.case_id} | Δ mDice={r.delta_mdice:+.3f} | target={region} | IG gap={gap:.2f}", fontsize=9); fig.tight_layout(); fig.savefig(OUT / "case_studies" / f"{r.group}_{r.case_id}.png", dpi=100); plt.close(fig)
    from brats_core import analysis
    cs = analysis.correction_stats(coarse, final, yi, (xi != 0).any(0)); err = (coarse != yi); 
    rows.append({"case_id": r.case_id, "group": r.group, "target_region": region, "ig_completeness_gap": gap, "occlusion_max_drop": float(occ.max()), "gradcam_mass_in_tumor": float(cam[yi > 0].sum() / max(cam.sum(), 1e-8)) if (yi > 0).any() else np.nan,
                 "entropy_mean_on_errors": float(ent[err].mean()) if err.any() else np.nan, "entropy_mean_on_correct": float(ent[~err].mean()), **cs})
XS = pd.DataFrame(rows); XS.to_csv(OUT / "xai_numeric_summary.csv", index=False); print(XS.round(3).to_string(index=False))
CHECKS.add("đã tạo hình case study cho mọi ca", 12, len(list((OUT / "case_studies").glob("*.png"))), len(list((OUT / "case_studies").glob("*.png"))) == len(CS))
CHECKS.add("IG completeness gap được báo cáo", "có số", float(XS.ig_completeness_gap.median()), bool(XS.ig_completeness_gap.notna().all()), critical=False)
'''))
    c.append(md("## 3. X6 (tùy chọn): PCA / UMAP đặc trưng bottleneck\nChỉ để *quan sát* cấu trúc đặc trưng (ET vs ED vs nền) — không dùng làm bằng chứng."))
    c.append(code(r'''
feats, labs = [], []
hook = (model.backbone.bott if hasattr(model, "backbone") else model.bott).register_forward_hook(lambda m, i, o: feats.append(o.detach().cpu()))
for cid in CS.case_id.unique()[:8]:
    img, seg, fg = D_.load_case(NPZ_DIR / f"{cid}.npz"); st = D_._window(centre(seg, fg), PATCH, seg.shape); xi, yi = D_.extract_patch(img, st, PATCH), D_.extract_patch(seg, st, PATCH)
    with torch.no_grad(): model(torch.from_numpy(xi)[None].to(DEVICE))
    f = feats[-1][0]; ds = torch.nn.functional.adaptive_avg_pool3d(torch.from_numpy(yi[None, None].astype(np.float32)), f.shape[1:])[0, 0].numpy().round().astype(int)
    pts = f.reshape(f.shape[0], -1).T.numpy(); feats_np = pts; labs += ds.reshape(-1).tolist(); feats[-1] = f
hook.remove()
X = np.concatenate([f.reshape(f.shape[0], -1).T.numpy() for f in feats]); y = np.array(labs)
from sklearn.decomposition import PCA
Z = PCA(2, random_state=0).fit_transform(X); plt.figure(figsize=(4.5, 4)); [plt.scatter(*Z[y == k].T, s=6, label=n, alpha=.6) for k, n in enumerate(["nền", "NCR/NET", "ED", "ET"]) if (y == k).any()]
plt.legend(); plt.title("PCA đặc trưng bottleneck (quan sát, không phải bằng chứng)"); plt.tight_layout(); plt.savefig(OUT / "pca_bottleneck.png", dpi=110); plt.close()
try:
    import umap; Zu = umap.UMAP(random_state=0).fit_transform(X); print("UMAP OK", Zu.shape)
except Exception as e:
    print("UMAP không cài được, bỏ qua (tùy chọn):", repr(e)[:80])
CHECKS.add("PCA đã tạo (tùy chọn)", "tùy chọn", (OUT / "pca_bottleneck.png").exists(), True, critical=False)
'''))
    c.append(code(FINAL))
    c += footer("1. Gửi `case_selection.csv`, `xai_numeric_summary.csv` và các hình `case_studies/`.\n2. Khi viết: mô tả *quan sát* (mô hình dựa vào T1ce quanh ET, entropy tập trung ở biên…) kèm ca thất bại; tránh suy diễn cơ chế bệnh học.")
    return c


# ======================================================================= 19 final report
def nb19():
    c = header("BRATS_Final_Reproducibility_Report — kiểm kê toàn bộ nghiên cứu",
        "Tổng hợp **mọi run và mọi notebook** thành báo cáo kiểm tra tái lập: split hash của từng run, checkpoint còn tồn tại, trạng thái PASS/FAIL của 18 notebook trước, thiết kế nào còn *chưa chạy*, và danh sách DOI/mã nguồn cần xác minh. Mục tiêu: một kỹ sư khác nhìn vào là biết chính xác cái gì đã làm, cái gì chưa.",
        "- **Tái lập (reproducibility)** nghĩa là người khác (hoặc chính bạn sau 6 tháng) có thể chạy lại và ra cùng kết quả: cần seed, cấu hình, phiên bản thư viện, hash split, checkpoint, log.\n- Báo cáo này **không tạo số mới**; nó chỉ kiểm kê và đánh dấu chỗ thiếu.",
        COMMON_INPUT_SRC + "- Add Input **tất cả output** của các notebook đã chạy (các thư mục `brats_*`), `brats2021-research-manifests`, và (nếu có) `literature.csv` đã điền.",
        "`final_run_inventory.csv`, `notebook_status.csv`, `design_completion_matrix.csv`, `literature_verification_status.csv`, `FINAL_REPORT.md`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_Final_Reproducibility_Report", "brats_final_report")
    c.append(md("## 1. Kiểm kê run (run_record.json)"))
    c.append(code(r'''
import pandas as pd
from brats_core.constants import SPLIT_SHA256
recs = []
for p in Path("/kaggle/input").rglob("run_record.json"):
    r = json.loads(p.read_text()); ck = p.parent / "checkpoint_best.pth"
    recs.append({"run_id": r["run_id"], "model": r["model"], "seed": r["seed"], "status": r["status"], "optimizer_steps": r["optimizer_steps"], "split_sha256_ok": r["split_sha256"] == SPLIT_SHA256, "n_params": r["n_params"],
                 "gpu": (r.get("env") or {}).get("gpu"), "torch": (r.get("env") or {}).get("torch"), "peak_vram_gb": r["peak_vram_gb"], "runtime_h": (r["runtime_s"] or 0) / 3600, "checkpoint_exists": ck.exists(), "code_commit": r.get("code_commit"), "path": str(p.parent)})
INV = pd.DataFrame(recs); INV.to_csv(OUT / "final_run_inventory.csv", index=False)
print(f"{len(INV)} run | completed {int((INV.status == 'completed').sum()) if len(INV) else 0} | GPU-giờ tổng đo được: {INV.runtime_h.sum():.1f}" if len(INV) else "Chưa có run_record.json nào trong input.")
if len(INV):
    CHECKS.add("mọi run dùng đúng split đã khóa", "100%", f"{int(INV.split_sha256_ok.sum())}/{len(INV)}", bool(INV.split_sha256_ok.all()))
    CHECKS.add("mọi run completed có checkpoint", "100%", f"{int(INV[INV.status=='completed'].checkpoint_exists.sum())}", bool(INV[INV.status == "completed"].checkpoint_exists.all()))
    CHECKS.add("code_commit được ghi (khuyến nghị)", "không None", int(INV.code_commit.notna().sum()), bool(INV.code_commit.notna().all()), critical=False)
else:
    CHECKS.add("có run để kiểm kê", ">0", 0, False)
'''))
    c.append(md("## 2. Trạng thái từng notebook (checks.json)"))
    c.append(code(r'''
ORDER = ["BRATS_E0_Recovery_and_Validation", "BRATS_E1_Preprocessing_Pilot_Validation", "BRATS_E1_Full_Preprocessing", "BRATS_E2_Training_Pilot", "BRATS_TN1_1_Backbone_Search", "BRATS_TN1_2_Context_Search",
         "BRATS_TN1_3_Refinement_Search", "BRATS_TN2_1_Fusion_Search", "BRATS_TN2_2_MRI_Modality_Guidance", "BRATS_TN2_3_Uncertainty_Evaluation", "BRATS_TN2_4_Selective_Refinement", "BRATS_TN3_1_Benchmark",
         "BRATS_TN3_2_Ablation", "BRATS_TN3_3_Robustness_and_Missing_Modality", "BRATS_TN3_4_External_Testing", "BRATS_TN3_5_Additional_Metrics_and_Compute", "BRATS_TN4_MultiSeed_Statistics", "BRATS_TN5_XAI_and_Error_Analysis"]
found = {}
for p in Path("/kaggle/input").rglob("checks.json"):
    d = json.loads(p.read_text()); found[d["notebook"]] = {"verdict": d["verdict"], "n_fail": sum(r["PASS/FAIL"] == "FAIL" for r in d["rows"]), "path": str(p)}
NS = pd.DataFrame([{"order": i + 1, "notebook": n, "status": found.get(n, {}).get("verdict", "NOT RUN / không có checks.json"), "n_fail_checks": found.get(n, {}).get("n_fail")} for i, n in enumerate(ORDER)]); NS.to_csv(OUT / "notebook_status.csv", index=False); print(NS.to_string(index=False))
CHECKS.add("18 notebook trước đều PASS", "18 PASS", int((NS.status == "PASS").sum()), bool((NS.status == "PASS").all()), critical=False)
'''))
    c.append(md("## 3. Ma trận hoàn thành theo thiết kế của giảng viên (cái gì còn thiếu?)"))
    c.append(code(r'''
MAP = {"T0 Data audit/split": "BRATS_E0_Recovery_and_Validation", "T1 Preprocessing đầy đủ": "BRATS_E1_Full_Preprocessing", "T1 Pilot E2": "BRATS_E2_Training_Pilot", "TN1.1 Backbone": "BRATS_TN1_1_Backbone_Search",
       "TN1.2 Context": "BRATS_TN1_2_Context_Search", "TN1.3 Refinement": "BRATS_TN1_3_Refinement_Search", "TN2.1 Fusion": "BRATS_TN2_1_Fusion_Search", "TN2.2 MRI guidance": "BRATS_TN2_2_MRI_Modality_Guidance",
       "TN2.3 Uncertainty": "BRATS_TN2_3_Uncertainty_Evaluation", "TN2.4 Selective refinement": "BRATS_TN2_4_Selective_Refinement", "TN3 Benchmark": "BRATS_TN3_1_Benchmark", "TN3 Ablation": "BRATS_TN3_2_Ablation",
       "TN3 Robustness": "BRATS_TN3_3_Robustness_and_Missing_Modality", "TN3 External": "BRATS_TN3_4_External_Testing", "TN3 Metrics+Compute": "BRATS_TN3_5_Additional_Metrics_and_Compute", "TN4 Multi-seed+Stats": "BRATS_TN4_MultiSeed_Statistics", "TN5 XAI+Error": "BRATS_TN5_XAI_and_Error_Analysis"}
DM = pd.DataFrame([{"design_item": k, "notebook": v, "status": found.get(v, {}).get("verdict", "CHƯA CHẠY")} for k, v in MAP.items()]); DM.to_csv(OUT / "design_completion_matrix.csv", index=False); print(DM.to_string(index=False))
'''))
    c.append(md("## 4. Tài liệu tham khảo / DOI cần xác minh\nĐọc `literature.csv` (mẫu ở `14_LITERATURE_REVIEW/`). **Không** tin DOI/mã nguồn của 36 tài liệu trong file thiết kế cho đến khi cột `doi_verified` và `code_verified` được điền bằng tay."))
    c.append(code(r'''
lit = find_one("literature.csv", roots=("/kaggle/input",), required=False)
if lit:
    L = pd.read_csv(lit); need = [c for c in ("doi_verified", "code_verified") if c in L]
    st = pd.DataFrame({"n_papers": [len(L)], **{f"{c}_yes": [int((L[c].astype(str).str.lower() == "yes").sum())] for c in need}}); st.to_csv(OUT / "literature_verification_status.csv", index=False); print(st.to_string(index=False))
    CHECKS.add("15–25 bài liên quan đã đọc/đối chiếu trước khi chốt novelty", "≥15 đã xác minh", st.to_dict("records")[0], len(L) >= 15 and ("doi_verified_yes" in st and st.doi_verified_yes.iloc[0] >= 15), critical=False)
else:
    CHECKS.add("có literature.csv", "tồn tại", "không", False, critical=False)
'''))
    c.append(md("## 5. Xuất báo cáo văn bản"))
    c.append(code(r'''
lines = ["# Final reproducibility report", "", f"- Split SHA256 khóa: `{SPLIT_SHA256}`", f"- Số run kiểm kê: {len(INV)}", ""]
lines += ["## Trạng thái notebook", NS.to_markdown(index=False) if hasattr(NS, "to_markdown") else NS.to_string(index=False), "", "## Ma trận thiết kế", DM.to_string(index=False), "",
          "## Lưu ý", "- Hạng mục 'CHƯA CHẠY' không được đưa vào luận văn/paper như kết quả.", "- Các bảng Test chỉ hợp lệ nếu `final_model.json` được khóa trước khi mở Test."]
(OUT / "FINAL_REPORT.md").write_text("\n".join(lines)); print("\n".join(lines[:6]))
'''))
    c.append(code(FINAL))
    c += footer("1. Nếu còn mục `CHƯA CHẠY`/`FAIL`: quay lại notebook tương ứng. Chỉ khi các mục trong phạm vi bài báo đều PASS mới bắt đầu viết kết quả.\n2. Lưu toàn bộ ZIP và dataset output vào kho lưu trữ nghiên cứu (kèm `FINAL_REPORT.md`).")
    return c
