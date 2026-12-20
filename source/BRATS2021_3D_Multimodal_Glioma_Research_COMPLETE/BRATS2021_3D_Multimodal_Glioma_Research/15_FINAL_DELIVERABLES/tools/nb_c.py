from nbtools import *
from nb_a import COMMON_INPUT_SRC

INPUT_STD = (COMMON_INPUT_SRC + "- `brats-e1-preprocessed` (output notebook 03) và `brats2021-research-manifests` (có `split.csv`).\n"
             "- `brats-configs`: chứa **`training_budget.json`** (từ E2, đã được xác nhận) {lock}\n- **GPU T4 bật**.\n"
             "- *(các phiên sau)* output của phiên trước làm input, rồi đặt `RESUME_DIR` ở ô cấu hình để tiếp tục.")

TN_COMMON = r'''
import numpy as np, pandas as pd, torch
from dataclasses import replace, asdict
from brats_core import splits, runner, experiment as E, components as C, repro, profiling, analysis
from brats_core.experiment import ExperimentConfig
from brats_core.constants import SEEDS_SCREEN, SEEDS_CONFIRM, SPLIT_SHA256

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPLIT_CSV = find_one("split.csv", roots=("/kaggle/input",)); SPLIT_DF = splits.verify_split_file(SPLIT_CSV)          # DỪNG nếu split sai
cands = sorted({p.parent for p in Path("/kaggle/input").rglob("*.npz") if p.parent.name == "cases"}, key=lambda d: -len(list(d.glob("*.npz"))))
NPZ_DIR = cands[0] if cands else find_dir_containing("*.npz", "cases"); META_DIR = NPZ_DIR.parent / "metadata"
try:
    BUDGET = json.loads(Path(find_one("training_budget.json", roots=("/kaggle/input",))).read_text())
except FileNotFoundError:
    raise FileNotFoundError("Thiếu training_budget.json. Hoàn thành E2, review training_budget_PROPOSAL.json với giảng viên rồi tạo file này (xem NOTEBOOK_EXECUTION_ORDER.md).")
P = int(BUDGET["patch"]); STEP_S = BUDGET.get("step_time_median_s_measured")
BASE = dict(patch=(P, P, P), max_steps=int(BUDGET.get("screen_steps", BUDGET["max_steps"])), val_every=int(BUDGET.get("val_every", 1000)),
            grad_accum=int(BUDGET.get("grad_accum", 1)), base_filters=int(BUDGET.get("base_filters", 16)), amp=bool(BUDGET.get("amp", True)))
RUNS, RESULTS = OUT / "runs", OUT / "results.csv"; RUNS.mkdir(exist_ok=True)
MAX_RUNS_THIS_SESSION = 2          # bảo vệ phiên Kaggle 12h: mỗi phiên chỉ chạy tối đa N cấu hình mới; chạy lại để làm tiếp (resume)
RESUME_DIR = None                  # vd "/kaggle/input/<output-phiên-trước>/@@OUT@@"
if RESUME_DIR:
    shutil.copytree(Path(RESUME_DIR) / "runs", RUNS, dirs_exist_ok=True)
    if (Path(RESUME_DIR) / "results.csv").exists(): shutil.copy(Path(RESUME_DIR) / "results.csv", RESULTS)
print("device:", DEVICE, "| patch:", P, "| steps/run:", BASE["max_steps"], "| step time đo ở E2 (s):", STEP_S)
CHECKS.add("split.csv khớp SHA256 khóa", SPLIT_SHA256[:12] + "…", "ok", True)
CHECKS.add("training_budget.json hợp lệ", "có patch", P, P % 16 == 0)

def pending_cfgs(cfgs):
    done_not_run = set(pd.read_csv(RESULTS).query("status != 'completed' and status != 'failed'").run) if RESULTS.exists() and "run" in pd.read_csv(RESULTS) else set()
    return [c for c in cfgs if not (RUNS / c.tag() / "summary.json").exists() and c.tag() not in done_not_run]

def cost_table(cfgs, patch=None):
    """Params / FLOPs per patch (torch FlopCounterMode, CPU) for every buildable config. Unbuildable -> reason (never invented)."""
    rows = []
    for c in cfgs:
        try:
            m = E.build_model(c); rows.append({"run": c.tag(), "params_M": C.n_params(m) / 1e6, "GFLOPs_per_patch": profiling.count_flops(m, patch or c.patch) / 1e9})
        except C.ComponentUnavailable as e:
            rows.append({"run": c.tag(), "params_M": np.nan, "GFLOPs_per_patch": np.nan, "reason": str(e)[:90]})
    return pd.DataFrame(rows)
'''

PLAN_RUN = r'''
pending = pending_cfgs(CFGS); n_total = len(CFGS)
print(f"{n_total} cấu hình | đã có kết quả {n_total - len(pending)} | còn {len(pending)}")
if STEP_S: print(f"≈ {E.gpu_hours_estimate(STEP_S, BASE['max_steps'], len(pending)):.1f} GPU-giờ cho phần còn lại (phép nhân số học từ step time ĐO Ở E2; chưa gồm validation/inference)")
batch = pending[:MAX_RUNS_THIS_SESSION]; print("Chạy trong phiên này:", [c.tag() for c in batch])
RES = runner.run_grid(batch, SPLIT_CSV, NPZ_DIR, RUNS, RESULTS, device=DEVICE, eval_split="val") if batch else pd.DataFrame()
'''

SELECT = r'''
ALL = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
cols = [c for c in ["exp_id", "backbone", "context", "refiner", "fusion", "guidance", "seed", "status", "mdice", "dice_ET", "dice_TC", "dice_WT", "mhd95", "n_params", "peak_vram_gb", "step_time_median_s", "reason"] if c in ALL]
if len(ALL): print(ALL[cols].round(4).to_string(index=False))
n_ok = int((ALL.status == "completed").sum()) if len(ALL) else 0
n_nr = int((ALL.status == "NOT_RUN").sum()) if len(ALL) else 0; n_fail = int((ALL.status == "failed").sum()) if len(ALL) else 0
CHECKS.add("mọi cấu hình đã có kết quả hoặc NOT_RUN có lý do", f"{len(CFGS)} cấu hình", f"{n_ok} completed, {n_nr} NOT_RUN, {n_fail} failed", n_ok + n_nr == len(CFGS) and n_fail == 0)
CHECKS.add("NOT_RUN đều có lý do (không bịa số)", "reason đủ", int(ALL[ALL.status == "NOT_RUN"].reason.notna().sum()) if n_nr else 0, True if not n_nr else bool(ALL[ALL.status == "NOT_RUN"].reason.notna().all()))
if n_ok:
    ranked = runner.write_selection(ALL, OUT / "selection_@@STAGE@@.json"); print("\nXếp hạng theo thiết kế (val mDSC; hòa ≤0.002 -> mHD95 -> VRAM):"); print(ranked.round(4).to_string(index=False))
    print("\nLƯU Ý: đây mới là kết quả seed 11 (sàng lọc). Quyết định cuối phải qua xác nhận top-2 + control với seed 11, 23, 47 và được giảng viên duyệt.")
'''

CONFIRM = r'''
RUN_CONFIRM = False      # True để chạy xác nhận top-2 + control với seed 23, 47 (seed 11 đã có)
if RUN_CONFIRM and n_ok:
    sel = json.loads((OUT / "selection_@@STAGE@@.json").read_text()); keys = ["backbone", "context", "refiner", "fusion", "guidance"]
    chosen = [{k: r[k] for k in keys} for r in sel["top"]] + ([sel["control"]] if sel.get("control") else [])
    conf = []
    for d in chosen:
        base_cfg = [c for c in CFGS if all(getattr(c, k) == d[k] for k in keys)][0]
        conf += runner.expand_seeds([base_cfg], [s for s in SEEDS_CONFIRM if s != 11])
    pend = pending_cfgs(conf); print(len(pend), "run xác nhận còn lại; chạy tối đa", MAX_RUNS_THIS_SESSION)
    runner.run_grid(pend[:MAX_RUNS_THIS_SESSION], SPLIT_CSV, NPZ_DIR, RUNS, RESULTS, device=DEVICE, eval_split="val")
'''

LOCK_CODE = r'''
try:
    LOCK = json.loads(Path(find_one("@@LOCKFILE@@", roots=("/kaggle/input",))).read_text())
except FileNotFoundError:
    raise FileNotFoundError("Thiếu @@LOCKFILE@@. Tạo từ selection_*.json của bước trước SAU KHI xác nhận với giảng viên (mẫu: 11_CONFIGS/locks/@@LOCKFILE@@.template).")
print("LOCK:", LOCK)
def cfg_from_lock(exp_id, seed=11, **over):
    d = dict(backbone=LOCK.get("backbone", "B1"), context=LOCK.get("context", "C0"), context_kwargs=LOCK.get("context_kwargs", {}), refiner=LOCK.get("refiner", "R0"),
             fusion=LOCK.get("fusion", "F0"), guidance=LOCK.get("guidance", "M8"), **LOCK.get("refiner_kwargs", {}))
    d.update(over); return ExperimentConfig(exp_id=exp_id, seed=seed, **BASE, **d)
'''


def tn_notebook(nb_name, out_name, title, goal, background, lock_file, cfg_code, extra_cells, stage, next_text, outputs_extra="", before_select=None):
    lock_in = f"và **`{lock_file}`** (xác nhận của bước trước)" if lock_file else ""
    c = header(title, goal, background, INPUT_STD.format(lock=lock_in),
               "`results.csv` (mỗi dòng một run, có `status`), `runs/<tag>/` (config, log, checkpoint, `per_patient_val.csv`, `run_record.json`), " f"`selection_{stage}.json`, bảng chi phí, {outputs_extra}`checks.json`, ZIP.")
    c += setup_cells(nb_name, out_name, need_gpu=True)
    c.append(md("## 1. Đầu vào, ngân sách huấn luyện và chế độ chạy an toàn"))
    c.append(code(TN_COMMON.replace("@@OUT@@", out_name)))
    if lock_file:
        c.append(md(f"## 2. Đọc cấu hình đã khóa từ bước trước (`{lock_file}`)\nBước trước chỉ *đề xuất*; file lock do **bạn tạo sau khi xác nhận** — notebook không tự chọn thay bạn."))
        c.append(code(LOCK_CODE.replace("@@LOCKFILE@@", lock_file)))
    c.append(md("## 3. Thiết kế thí nghiệm của notebook này (danh sách cấu hình)"))
    c.append(code(cfg_code))
    c.append(code(r'''
(OUT / "configs.json").write_text(json.dumps([asdict(c) for c in CFGS], indent=2, default=str))
print(pd.DataFrame([{"tag": c.tag(), "seed": c.seed} for c in CFGS]).to_string(index=False))
COST = cost_table(CFGS); COST.to_csv(OUT / "cost_table.csv", index=False); print("\n", COST.round(3).to_string(index=False))
'''))
    c.append(md("## 4. Chạy (tuần tự, có resume, mỗi phiên tối đa `MAX_RUNS_THIS_SESSION` cấu hình)\n"
                "Mỗi run: huấn luyện **chỉ trên Train**, chọn checkpoint theo mDSC trên một tập con Val cố định, rồi đánh giá trên **toàn bộ Val** (không đụng Test). "
                "Thành phần không chạy được → dòng `NOT_RUN` kèm lý do."))
    c.append(code(PLAN_RUN))
    if before_select:
        c += before_select
    c.append(md("## 5. Kết quả, xếp hạng theo quy tắc của thiết kế"))
    c.append(code(SELECT.replace("@@STAGE@@", stage)))
    c.append(md("## 6. (Tùy chọn) Xác nhận top-2 + control với seed 11, 23, 47"))
    c.append(code(CONFIRM.replace("@@STAGE@@", stage)))
    c.append(code(FINAL))
    c += footer(next_text)
    return c


# ======================================================================= 05 TN1.1
def nb05():
    cfg = r'''
CFGS = [ExperimentConfig(exp_id="TN1_1", backbone=b, context="C0", refiner="R0", fusion="F0", guidance="M8", seed=11, **BASE) for b in ["B1", "B2", "B3", "B4", "B5", "B6"]]
print(pd.DataFrame(C.BACKBONES).T[["name", "status"]].to_string())
'''
    extra = [md("## 4b. Backbone chạy bằng framework ngoài (B4 MedNeXt-S, B5/B6 nnU-Net v2)\n"
                "Các backbone này có pipeline huấn luyện riêng. Quy trình hợp lệ: (1) huấn luyện bằng framework gốc **trên đúng 1.000 ca Train** của `split.csv` (dùng danh sách ID, không chia lại), "
                "(2) xuất dự đoán Val dạng NIfTI **nhãn gốc 0/1/2/4, không gian gốc**, tên `BraTS2021_xxxxx.nii.gz`, (3) Add Input thư mục dự đoán và điền `EXT_PRED_DIRS` bên dưới. "
                "Notebook đánh giá chúng bằng **cùng code metric** sau khi chuyển về không gian crop. Thiếu dự đoán → dòng `missing_prediction`; không có thư mục → ghi **chưa tái lập được**, không điền số."),
             code(r'''
EXT_PRED_DIRS = {}      # vd {"B5_nnUNetv2_3d_fullres": "/kaggle/input/nnunet-b5-val-preds", "B4_MedNeXt_S": "/kaggle/input/mednext-val-preds"}
VAL_IDS = [i for i in splits.ids_of(SPLIT_DF, "val") if (NPZ_DIR / f"{i}.npz").exists()]
ext_rows = []
for name, d in EXT_PRED_DIRS.items():
    df = analysis.evaluate_prediction_dir(d, VAL_IDS, NPZ_DIR, META_DIR); df.insert(0, "model", name); df.to_csv(OUT / f"external_eval_{name}.csv", index=False)
    ext_rows.append({"model": name, "evaluated": int((df.status == "evaluated").sum()), "missing": int((df.status != "evaluated").sum()), "mdice": df.mdice.mean(), "mhd95": df.mhd95.mean()})
EXT = pd.DataFrame(ext_rows) if ext_rows else pd.DataFrame(columns=["model"])
status = pd.DataFrame([{"id": k, "name": v["name"], "status_in_this_project": ("evaluated from external predictions" if any(k in n for n in EXT_PRED_DIRS) else "NOT reproduced yet: " + v["status"])} for k, v in C.BACKBONES.items() if k in ("B4", "B5", "B6")])
status.to_csv(OUT / "external_backbone_status.csv", index=False); print(status.to_string(index=False)); print(EXT.to_string(index=False))
CHECKS.add("B4–B6: trạng thái ghi trung thực (không có số chưa chạy)", "evaluated hoặc NOT reproduced", status.status_in_this_project.tolist(), True, critical=False)
''')]
    return tn_notebook("BRATS_TN1_1_Backbone_Search", "brats_tn1_1_backbone", "BRATS_TN1_1_Backbone_Search — tìm backbone B1–B6",
        "So sánh các backbone **cùng dữ liệu, cùng split, cùng điều kiện huấn luyện** (không context, không refiner) để chọn nền cho TN1.2/TN1.3. Ghi params, FLOPs/patch, VRAM, thời gian; đánh giá Dice ET/TC/WT, HD95 trên **Validation**.",
        "- **Backbone**: phần mạng trích đặc trưng và phân đoạn (U-Net, DynUNet, SegResNet, MedNeXt, nnU-Net).\n- **Công bằng so sánh**: cùng ca Train, cùng augmentation, cùng số optimizer step, cùng seed; khác biệt <0.002 mDSC coi là *hòa* và xét tiếp HD95 rồi VRAM (quy tắc thiết kế).\n"
        "- **Tái lập (reproduce)**: chỉ được ghi 'đã tái lập' khi *thực sự chạy được và kiểm chứng*. B2/B3 cần MONAI tương thích; B4–B6 cần framework riêng (xem 4b).",
        None, cfg, extra, "TN1_1",
        "1. Tải ZIP; gửi `results.csv`, `selection_TN1_1.json`, `cost_table.csv`, `checks.json`.\n2. Sau khi xác nhận top-2 + control (seed 11/23/47) với giảng viên, tạo **`lock_TN1_1.json`**: `{\"backbone\": \"B1\", \"confirmed_by\": \"...\"}` (mẫu trong `11_CONFIGS/locks/`).\n"
        "3. **Điều kiện sang TN1.2:** có `lock_TN1_1.json`. Lưu ý: context hiện chỉ gắn được vào B1 (xem `OPEN_QUESTIONS.md` Q8).", "bảng trạng thái backbone ngoài, ")


# ======================================================================= 06 TN1.2
def nb06():
    cfg = r'''
B = LOCK["backbone"]
ks = [("C0", {}), ("C1", {}), ("C2", {"k": 5}), ("C2", {"k": 7}), ("C3", {}), ("C4", {}), ("C5", {})]
CFGS = [cfg_from_lock("TN1_2", context=c, context_kwargs=kw, refiner="R0", fusion="F0") for c, kw in ks]
# Đối chứng CNN khớp tham số (A7): khớp với số tham số của context large-kernel k=7
ch = BASE["base_filters"] * 2 ** 4
target = C.n_params(C.build_context("C2", ch, k=7)); CFGS.append(cfg_from_lock("TN1_2", context="CM", context_kwargs={"target_params": target}, refiner="R0", fusion="F0"))
print("tham số context C2(k=7):", target, "| C1:", C.n_params(C.build_context("C1", ch)), "| C4:", C.n_params(C.build_context("C4", ch)))
'''
    extra = [md("## 4b. Kiểm soát tham số và token\nMọi cải thiện phải đặt cạnh **số tham số/FLOPs thêm vào**. `CM` là CNN residual khớp ±5% tham số với C2 — nếu C2 chỉ hơn C0 mà không hơn CM thì lợi ích có thể chỉ do mô hình lớn hơn. "
                "C4 (attention) dùng toàn bộ token ở bottleneck: kiểm tra số token ≤ giới hạn; C5 (Mamba) cần `mamba_ssm` + CUDA, nếu không cài được sẽ là `NOT_RUN`."),
             code(r'''
tok = (P // 16) ** 3
print(f"số token ở bottleneck với patch {P}: {tok}")
CHECKS.add("C4: số token ≤ 4096", "≤4096", tok, tok <= 4096, critical=False)
rel = COST.assign(rel_params=lambda d: d.params_M / d.params_M.iloc[0] - 1, rel_flops=lambda d: d.GFLOPs_per_patch / d.GFLOPs_per_patch.iloc[0] - 1); print(rel.round(3).to_string(index=False))
''')]
    return tn_notebook("BRATS_TN1_2_Context_Search", "brats_tn1_2_context", "BRATS_TN1_2_Context_Search — context module C0–C5",
        "Giữ **backbone cố định** (từ TN1.1), chỉ thay context module ở bottleneck: Identity, Residual Conv3D, large-kernel depthwise (k=5/7), dilated, MHSA+FFN, SSM/Mamba, và đối chứng CNN khớp tham số.",
        "- **Context (ngữ cảnh)**: giúp một voxel 'nhìn' được vùng rộng hơn (receptive field lớn hơn). Mỗi cách làm theo một ý tưởng khác nhau (kernel lớn, giãn nở, attention, state-space).\n- **Kiểm soát độ lớn**: mô hình lớn hơn thường tốt hơn; phải so với đối chứng cùng số tham số trước khi kết luận context 'thông minh hơn'.\n"
        "- C4/C5 là nhánh **có điều kiện** (VRAM / kernel CUDA); không chạy được thì ghi lý do.",
        "lock_TN1_1.json", cfg, extra, "TN1_2",
        "1. Tải ZIP, gửi `results.csv`, `selection_TN1_2.json`, `cost_table.csv`.\n2. Tạo **`lock_TN1_2.json`**: `{\"backbone\":\"B1\",\"context\":\"C2\",\"context_kwargs\":{\"k\":7}}` (hoặc `C0` nếu không context nào giúp được rõ ràng).\n3. **Điều kiện sang TN1.3:** có lock này.")


# ======================================================================= 07 TN1.3
def nb07():
    cfg = r'''
def mk(r, **kw): return cfg_from_lock("TN1_3", refiner=r, fusion="F0", guidance="M8", **kw)
CFGS = [mk("R0")]
CFGS += [mk("R1", boundary_lambda=l) for l in (0.01, 0.05, 0.1)]
CFGS += [mk("R2")]
CFGS += [mk("R3", band_mm=b) for b in (2.0, 4.0, 8.0)]
CFGS += [mk("R4"), mk("R4", topk_frac=0.1)]
CFGS += [mk("R5", combine="max"), mk("R5", combine="prod")]
CFGS += [mk("R6")]        # R6 cần bản đồ nguy cơ lỗi OOF (U5): sẽ là NOT_RUN nếu chưa có
'''
    extra = [md("## 4b. Chẩn đoán refiner: có sửa đúng chỗ không? (GT chỉ dùng để **đánh giá** sau khi dự đoán)\n"
                "Trên patch tâm-u của ca Val: số voxel được **sửa đúng** (sai→đúng), **làm hỏng** (đúng→sai), tỷ lệ vùng gate và mức giàu lỗi (*enrichment* = tỷ lệ lỗi trong gate / tỷ lệ lỗi nền). "
                "Enrichment ≈ 1 nghĩa là gate chọn vùng không tốt hơn ngẫu nhiên."),
             code(r'''
VAL_IDS = [i for i in splits.ids_of(SPLIT_DF, "val") if (NPZ_DIR / f"{i}.npz").exists()][:10]
diag = []
for rd in sorted(RUNS.glob("TN1_3_*")):
    if not (rd / "summary.json").exists(): continue
    m, cfg_r = E.load_run_model(rd, DEVICE)
    if getattr(m, "gate", None) is None: continue
    d = analysis.patch_gate_diagnostics(m, VAL_IDS, NPZ_DIR, SPLIT_DF, cfg_r.patch, DEVICE, n_patches=20); d.insert(0, "run", rd.name); diag.append(d)
DIAG = pd.concat(diag) if diag else pd.DataFrame()
if len(DIAG):
    agg = DIAG.groupby("run")[[c for c in ["fixed", "broken", "net_gain", "changed", "gate_fraction", "gate_precision", "gate_recall", "enrichment"] if c in DIAG]].mean().round(3); print(agg.to_string()); agg.to_csv(OUT / "refiner_diagnostics.csv")
else:
    print("Chưa có run refiner nào hoàn thành.")
'''),
             md("## 4c. Phân tích theo nhóm bệnh nhân (ET rỗng / ET nhỏ / TC nhỏ) — ngưỡng Q1 cố định từ **Train**\nĐọc `train_volume_thresholds.json` (notebook 01). Nhóm dùng để *báo cáo*, không dùng để chọn lại ngưỡng."),
             code(r'''
th_path = find_one("train_volume_thresholds.json", roots=("/kaggle/input",), required=False)
if th_path and RESULTS.exists():
    TH = json.loads(Path(th_path).read_text()); rows = []
    for pp in RUNS.glob("TN1_3_*/per_patient_val.csv"):
        d = pd.read_csv(pp).merge(SPLIT_DF[["case_id", "vox_et"]], on="case_id")
        d["group"] = np.where(d.vox_et == 0, "ET_empty", np.where(d.vox_et <= TH["et_q1"], "ET_small", "ET_medium_large")); d["run"] = pp.parent.name; rows.append(d)
    if rows:
        G = pd.concat(rows).groupby(["run", "group"]).agg(n=("case_id", "count"), dice_ET=("dice_ET", "mean"), mdice=("mdice", "mean")).round(3); G.to_csv(OUT / "group_results.csv"); print(G.to_string())
else:
    print("Cần train_volume_thresholds.json (notebook 01) và ít nhất một run.")
''')]
    return tn_notebook("BRATS_TN1_3_Refinement_Search", "brats_tn1_3_refinement", "BRATS_TN1_3_Refinement_Search — refinement R0–R6",
        "Với backbone+context đã khóa, so sánh các cách tinh chỉnh dự đoán: không refine, boundary loss (λ 0.01/0.05/0.1), residual CNN, gate biên (2/4/8 mm), gate entropy, gate biên+entropy (max/prod), và gate theo nguy cơ lỗi (chỉ khi có OOF).",
        "- **Refiner**: một CNN nhỏ nhận ảnh MRI + xác suất dự đoán thô và đề xuất *hiệu chỉnh* logit: `Z_final = Z0 + G ⊙ R(...)`.\n- **Gate G**: mặt nạ cho biết 'chỗ nào được phép sửa'. Gate **chỉ dùng thông tin dự đoán** (biên của mask dự đoán, entropy) — không bao giờ dùng ground truth khi suy luận.\n"
        "- **Entropy cao ≠ sai**: ta kiểm tra bằng *enrichment* thay vì giả định.\n- **R6** cần bản đồ nguy cơ lỗi *out-of-fold*; chưa có thì `NOT_RUN`.",
        "lock_TN1_2.json", cfg, extra, "TN1_3",
        "1. Gửi `results.csv`, `selection_TN1_3.json`, `refiner_diagnostics.csv`, `group_results.csv`.\n2. Tạo **`lock_TN1_3.json`** (kèm `refiner_kwargs`, ví dụ `{\"backbone\":\"B1\",\"context\":\"C2\",\"context_kwargs\":{\"k\":7},\"refiner\":\"R3\",\"refiner_kwargs\":{\"band_mm\":4.0}}`).\n"
        "3. **Điều kiện sang TN2.1:** có lock; đã đọc kỹ cột `broken` (refiner có làm hỏng kết quả không).", "chẩn đoán refiner, kết quả theo nhóm, ")


# ======================================================================= 08 TN2.1
def nb08():
    cfg = r'''
CFGS = [cfg_from_lock("TN2_1", fusion=f, guidance="M8", refiner=LOCK["refiner"] if LOCK.get("refiner", "R0") not in ("R0", "R1") else "R2") for f in ["F0", "F1", "F2", "F3", "F4", "F5"]]
print("Refiner cố định cho mọi F:", CFGS[0].refiner)
'''
    extra = [md("## 4b. Modality nào đóng góp? (F3: trọng số softmax học được)\nVới F3, trọng số `softmax(w)` của 4 chuỗi cho biết mô hình *ưu tiên* chuỗi nào ở đầu vào refiner. Đây là **gợi ý mô tả**, không phải bằng chứng nhân quả (xem TN3.3 và TN5)."),
             code(r'''
for rd in RUNS.glob("TN2_1_*_F3_*"):
    if (rd / "checkpoint_best.pth").exists():
        sd = torch.load(rd / "checkpoint_best.pth", map_location="cpu")["model"]; k = [k for k in sd if k.endswith("fusion.w")]
        if k:
            w = torch.softmax(sd[k[0]], 0).numpy(); print(rd.name, dict(zip(["T1", "T1ce", "T2", "FLAIR"], w.round(3).tolist())))
            pd.DataFrame({"modality": ["T1", "T1ce", "T2", "FLAIR"], "weight": w}).to_csv(OUT / "f3_modality_weights.csv", index=False)
''')]
    return tn_notebook("BRATS_TN2_1_Fusion_Search", "brats_tn2_1_fusion", "BRATS_TN2_1_Fusion_Search — fusion F0–F5 ở đầu vào refiner",
        "Giữ cấu trúc refiner **cố định** (kênh vào = 4 MRI/đặc trưng fusion + 4 xác suất + U + G) và chỉ thay cách hợp nhất 4 chuỗi MRI: concat, stem+1×1, mean/add, softmax học được, gate không gian, cross-attention token đã pooling.",
        "- **Fusion**: cách kết hợp thông tin 4 chuỗi MRI. Early-concat đơn giản; các cách khác cho mô hình *tự học* chuỗi nào quan trọng ở từng vị trí.\n- Mọi F cho ra **cùng số kênh (4)** để refiner không đổi; khác biệt về VRAM/tham số được báo cáo ở bảng chi phí.\n- F5 dùng pooling toàn cục nên **không** dùng được cho selective refinement theo cube (TN2.4).",
        "lock_TN1_3.json", cfg, extra, "TN2_1",
        "1. Gửi `results.csv`, `selection_TN2_1.json`, `cost_table.csv`, `f3_modality_weights.csv`.\n2. Tạo **`lock_TN2_1.json`** = lock_TN1_3 + `\"fusion\": \"F?\"`.\n3. **Điều kiện sang TN2.2:** có lock.")


# ======================================================================= 09 TN2.2
def nb09():
    cfg = r'''
CFGS = [cfg_from_lock("TN2_2", guidance=m) for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]]
print({m: __import__("brats_core.refinement", fromlist=["GUIDANCE"]).GUIDANCE[m] for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]}, "(0=T1, 1=T1ce, 2=T2, 3=FLAIR)")
CHECKS.add("M6 = T2 + FLAIR theo thiết kế", [2, 3], __import__("brats_core.refinement", fromlist=["GUIDANCE"]).GUIDANCE["M6"], __import__("brats_core.refinement", fromlist=["GUIDANCE"]).GUIDANCE["M6"] == [2, 3])
'''
    extra = [md("## 4b. Kiểm tra: số tham số/kênh không đổi giữa M0–M8\nBackbone luôn nhận đủ 4 modality; chỉ *refiner* bị zero các kênh không được phép dùng (sau chuẩn hóa). Nếu số tham số khác nhau là có lỗi thiết kế."),
             code(r'''
pc = COST.params_M.round(6).nunique(); print("số giá trị params khác nhau:", pc)
CHECKS.add("params giống nhau cho M0–M8", 1, pc, pc == 1)
''')]
    return tn_notebook("BRATS_TN2_2_MRI_Modality_Guidance", "brats_tn2_2_guidance", "BRATS_TN2_2_MRI_Modality_Guidance — MRI guidance M0–M8 cho refiner",
        "Hỏi: refiner cần **thông tin MRI nào** để sửa tốt? Backbone luôn thấy đủ 4 chuỗi; refiner chỉ được dùng tập con (M0 không dùng, M1–M4 một chuỗi, M5 T1+T1ce, M6 T2+FLAIR, M7 T1ce+FLAIR, M8 cả bốn). Mỗi cấu hình được **huấn luyện lại**.",
        "- **Zero sau chuẩn hóa**: kênh bị loại được đặt = 0 (giá trị trung bình sau Z-score) thay vì đổi kiến trúc, để so sánh công bằng.\n- Đây **không** phải thí nghiệm 'thiếu modality' (TN3.3) mà là thí nghiệm *refiner cần MRI nào*.",
        "lock_TN2_1.json", cfg, extra, "TN2_2",
        "1. Gửi `results.csv`, `selection_TN2_2.json`.\n2. Tạo **`lock_TN2_2.json`** = lock_TN2_1 + `\"guidance\": \"M?\"`.\n3. **Điều kiện sang TN2.3:** có lock và đã có checkpoint của cấu hình đề xuất.")


# ======================================================================= 10 TN2.3
def nb10():
    c = header("BRATS_TN2_3_Uncertainty_Evaluation — U1–U6",
        "Đánh giá **uncertainty có thực sự dự báo lỗi không**: margin (U1), entropy (U2), MC dropout (U3, cần mô hình train với dropout), TTA-variance (U4), nguy cơ lỗi OOF (U5, có điều kiện), oracle (U6, chỉ làm cận trên). Đồng thời đo calibration (NLL, Brier, ECE).",
        "- **Calibration**: khi mô hình nói 'chắc chắn 90%' thì có đúng 90% không? **ECE** đo độ lệch; **NLL/Brier** đo chất lượng xác suất.\n- **Error AUROC/AUPRC**: nếu xếp voxel theo uncertainty giảm dần thì voxel *sai* có đứng trước voxel *đúng* không? AUROC≈0.5 nghĩa là uncertainty vô dụng.\n"
        "- **Risk–coverage / AURC**: nếu từ chối dự đoán ở những voxel kém chắc chắn nhất thì sai số còn lại giảm bao nhiêu?\n- **Oracle (U6)** dùng ground truth nên chỉ là *cận trên phân tích*, không phải phương pháp triển khai. **OOF (U5)** phải dựa trên dự đoán out-of-fold.",
        INPUT_STD.format(lock="và **`lock_TN2_2.json`** (có `run_tag` của run cần đánh giá)") + "\n- Output TN2.2 của run đó (thư mục `runs/<run_tag>` có `checkpoint_best.pth`, `run_record.json`).",
        "`uncertainty_per_case.csv`, `uncertainty_summary.csv`, `risk_coverage.png`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN2_3_Uncertainty_Evaluation", "brats_tn2_3_uncertainty", need_gpu=True)
    c.append(md("## 1. Nạp mô hình đã khóa và ca Validation"))
    c.append(code(TN_COMMON.replace("@@OUT@@", "brats_tn2_3_uncertainty") + LOCK_CODE.replace("@@LOCKFILE@@", "lock_TN2_2.json") + r'''
RUN_DIR = find_dir_containing("run_record.json", LOCK["run_tag"], roots=("/kaggle/input",))
MODEL, CFG = E.load_run_model(RUN_DIR, DEVICE); print("run:", RUN_DIR.name, "| dropout:", CFG.dropout)
N_CASES = 20
VAL_IDS = [i for i in splits.ids_of(SPLIT_DF, "val") if (NPZ_DIR / f"{i}.npz").exists()][:N_CASES]; splits.assert_ids_in_split(VAL_IDS, SPLIT_DF, ("val",))
CHECKS.add("chỉ dùng ca Validation", "100% val", len(VAL_IDS), True)
'''))
    c.append(md("## 2. Chạy bộ đánh giá uncertainty trên từng ca\nU3 chỉ chạy nếu run có dropout>0; U5 cần bản đồ OOF (chưa có → `NOT_RUN`); U6 chạy với nhãn *oracle* rõ ràng trong tên cột."))
    c.append(code(r'''
from brats_core.data import load_case
kinds = ["U1", "U2", "U4"] + (["U3"] if CFG.dropout > 0 else []) + ["U6"]
rows, NOT_RUN = [], {}
if CFG.dropout == 0: NOT_RUN["U3"] = "run không huấn luyện với dropout (cần biến thể dropout>0)"
NOT_RUN["U5"] = "cần bản đồ nguy cơ lỗi OOF (huấn luyện k-fold trên Train): chưa có"
for cid in VAL_IDS:
    img, seg, fg = load_case(NPZ_DIR / f"{cid}.npz")
    out = analysis.uncertainty_suite(MODEL, img, seg, fg, CFG.patch, DEVICE, kinds=tuple(kinds), oracle=True)
    r = {"case_id": cid, **{f"cal_{k}": v for k, v in out["calibration"].items()}}
    for k, v in out["scores"].items(): r.update({f"{k}_{m}": x for m, x in v.items()})
    rows.append(r)
    if cid == VAL_IDS[0]:
        from brats_core.metrics import risk_coverage_curve
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(5, 3.8))
        for k, m in out["maps"].items():
            cv, rk = risk_coverage_curve(m, out["pred"], seg, fg); plt.plot(cv, rk, label=k)
        plt.xlabel("coverage"); plt.ylabel("risk (error rate)"); plt.legend(); plt.title(f"Risk–coverage ({cid})"); plt.tight_layout(); plt.savefig(OUT / "risk_coverage.png", dpi=120); plt.close()
U = pd.DataFrame(rows); U.to_csv(OUT / "uncertainty_per_case.csv", index=False)
cols = [c for c in U if c.endswith(("err_auroc", "err_auprc", "aurc")) or c.startswith("cal_")]
S = U[cols].agg(["mean", "std"]).T.round(4); S.to_csv(OUT / "uncertainty_summary.csv"); print(S.to_string())
pd.Series(NOT_RUN).to_csv(OUT / "uncertainty_not_run.csv", header=["reason"]); print("\nNOT_RUN:", NOT_RUN)
auc = U[[c for c in U if c.endswith("err_auroc") and "ORACLE" not in c]].mean()
CHECKS.add("U1/U2/U4 đã tính (AUROC lỗi)", "có giá trị", auc.round(3).to_dict(), bool(auc.notna().any()))
CHECKS.add("oracle U6 là cận trên (AUROC≈1) và được gắn nhãn", "≈1.0", round(float(U["U6_ORACLE_UPPER_BOUND_err_auroc"].mean()), 3), float(U["U6_ORACLE_UPPER_BOUND_err_auroc"].mean()) > 0.99)
CHECKS.add("NOT_RUN có lý do", "đủ", list(NOT_RUN), True, critical=False)
'''))
    c.append(code(FINAL))
    c += footer("1. Gửi `uncertainty_summary.csv`, `uncertainty_not_run.csv`, `risk_coverage.png`.\n2. Diễn giải đúng: AUROC > 0.5 đáng kể mới nói uncertainty *có liên quan* đến lỗi; không suy ra 'entropy cao = sai'.\n3. **Điều kiện sang TN2.4:** chọn chiến lược chấm điểm cube dựa trên kết quả này (ghi lại lý do).")
    return c


# ======================================================================= 11 TN2.4
def nb11():
    c = header("BRATS_TN2_4_Selective_Refinement — chỉ refine những cube cần thiết",
        "Thay vì refine toàn bộ ảnh, chọn top-K% cube 32³ (halo 8) theo chiến lược: random, boundary, entropy, margin, error-risk, refinement-gain, oracle-gain. Đo thay đổi Dice/HD95, số cube, **tỷ lệ voxel thay đổi**, thời gian và FLOPs *thực đo*.",
        "- **Cube + halo**: ảnh chia thành khối 32³ không chồng lấn; khi refine một cube, đưa thêm viền 8 voxel (halo) để refiner thấy ngữ cảnh, nhưng chỉ ghi lại phần lõi.\n- **Ngân sách K**: 10% / 25% / 50% / 100% số cube có não.\n- **Không tuyên bố tiết kiệm FLOPs** nếu gate vẫn tính dày đặc trên toàn ảnh: ta tách FLOPs của *refiner* khỏi *backbone/gate* và báo cả hai.\n"
        "- **Lưu ý kỹ thuật**: refiner dùng InstanceNorm nên refine theo cửa sổ **không đồng nhất tuyệt đối** với refine dày đặc; ta đo `voxel_change_vs_dense` để định lượng sai khác.",
        INPUT_STD.format(lock="và **`lock_TN2_2.json`** (`run_tag` có refiner, fusion ≠ F5)"), "`selective_per_case.csv`, `selective_summary.csv`, `selective_flops.json`, `checks.json`, ZIP.")
    c += setup_cells("BRATS_TN2_4_Selective_Refinement", "brats_tn2_4_selective", need_gpu=True)
    c.append(code(TN_COMMON.replace("@@OUT@@", "brats_tn2_4_selective") + LOCK_CODE.replace("@@LOCKFILE@@", "lock_TN2_2.json") + r'''
RUN_DIR = find_dir_containing("run_record.json", LOCK["run_tag"], roots=("/kaggle/input",))
MODEL, CFG = E.load_run_model(RUN_DIR, DEVICE); print("run:", RUN_DIR.name, "| refiner:", CFG.refiner, "| fusion:", CFG.fusion)
N_CASES = 15
VAL_IDS = [i for i in splits.ids_of(SPLIT_DF, "val") if (NPZ_DIR / f"{i}.npz").exists()][:N_CASES]; splits.assert_ids_in_split(VAL_IDS, SPLIT_DF, ("val",))
CHECKS.add("chỉ dùng Validation", "100% val", len(VAL_IDS), True)
CHECKS.add("model có refiner và fusion ≠ F5", "đúng", f"{CFG.refiner}/{CFG.fusion}", CFG.refiner in ("R2", "R3", "R4", "R5") and CFG.fusion != "F5")
'''))
    c.append(md("## 1. Chạy các chiến lược × ngân sách\n`random` dùng seed độc lập. `error_risk` và `refinement_gain` cần mô hình OOF → `NOT_RUN`. `oracle_gain` chạy với cờ oracle (cận trên phân tích)."))
    c.append(code(r'''
from brats_core.data import load_case
from brats_core.metrics import evaluate_case
POLICIES = ["random", "boundary", "entropy", "margin", "error_risk", "refinement_gain", "oracle_gain"]; BUDGETS = [0.10, 0.25, 0.50, 1.00]
rows, nr = [], {}
for cid in VAL_IDS:
    img, seg, fg = load_case(NPZ_DIR / f"{cid}.npz"); base_done = False
    for pol in POLICIES:
        for bd in BUDGETS:
            try:
                o = analysis.selective_predict(MODEL, img, CFG.patch, policy=pol, budget=bd, device=DEVICE, gt=seg, allow_oracle=(pol == "oracle_gain"), seed=int(cid[-5:]))
            except C.ComponentUnavailable as e:
                nr[pol] = str(e); continue
            m = evaluate_case(o["pred"], seg); inf = o["info"]
            rows.append({"case_id": cid, "policy": pol + ("_ORACLE" if pol == "oracle_gain" else ""), "budget": bd, "mdice": m["mdice"], "mhd95": m["mhd95"], "dice_ET": m["dice_ET"], **{k: inf[k] for k in ("n_cubes_refined", "n_brain_cubes", "voxel_fraction_processed_with_halo", "voxel_change_rate", "voxel_change_vs_dense", "t_backbone_s", "t_refine_s")}})
            if not base_done:
                for nm, pr in (("coarse", o["coarse_pred"]), ("dense", o["dense_pred"])):
                    mm = evaluate_case(pr, seg); rows.append({"case_id": cid, "policy": nm, "budget": 0.0 if nm == "coarse" else 1.0, "mdice": mm["mdice"], "mhd95": mm["mhd95"], "dice_ET": mm["dice_ET"]})
                base_done = True
SEL = pd.DataFrame(rows); SEL.to_csv(OUT / "selective_per_case.csv", index=False)
SUM = SEL.groupby(["policy", "budget"]).mean(numeric_only=True).round(4); SUM.to_csv(OUT / "selective_summary.csv"); print(SUM[["mdice", "mhd95", "n_cubes_refined", "voxel_fraction_processed_with_halo", "voxel_change_rate", "voxel_change_vs_dense"]].to_string())
pd.Series(nr).to_csv(OUT / "selective_not_run.csv", header=["reason"]); print("NOT_RUN:", nr)
CHECKS.add("các policy chạy được đã có kết quả", "random, boundary, entropy, margin, oracle", sorted(set(SEL.policy)), {"random", "boundary", "entropy", "margin"} <= set(SEL.policy))
CHECKS.add("error_risk/refinement_gain được ghi NOT_RUN (không bịa)", "NOT_RUN + lý do", list(nr), {"error_risk", "refinement_gain"} <= set(nr), critical=False)
'''))
    c.append(md("## 2. FLOPs thực đo: refiner dày đặc vs chọn lọc\nFLOPs đo bằng `FlopCounterMode` trên cửa sổ (core+halo) rồi nhân số cube đã xử lý. **Backbone và việc tính gate vẫn dày đặc**, nên tổng FLOPs không giảm theo tỷ lệ này."))
    c.append(code(r'''
from torch.utils.flop_counter import FlopCounterMode
with torch.no_grad(), FlopCounterMode(display=False) as fc: MODEL.refiner(torch.zeros(1, 10, 48, 48, 48, device=DEVICE))
f_win = fc.get_total_flops(); f_bb = profiling.count_flops(MODEL.backbone, CFG.patch, device="cpu")
dense_vox = float(np.mean([1.0]))
FL = {"refiner_flops_per_48^3_window": f_win, "refiner_flops_per_voxel": f_win / 48 ** 3, "backbone_flops_per_patch": f_bb, "patch": CFG.patch,
      "note": "tổng FLOPs = backbone (dày đặc) + gate (dày đặc) + refiner (chỉ trên cube chọn). Chỉ phần refiner giảm theo voxel_fraction_processed_with_halo."}
sel_only = SEL[SEL.policy.isin(["boundary", "entropy", "margin", "random"])].groupby("budget").voxel_fraction_processed_with_halo.mean()
FL["refiner_flops_relative_to_dense_by_budget"] = sel_only.round(3).to_dict(); (OUT / "selective_flops.json").write_text(json.dumps(FL, indent=2, default=str)); print(json.dumps(FL, indent=2, default=str))
claims = {b: (v < 1.0) for b, v in sel_only.items()}
print("\nĐược phép nói 'giảm FLOPs của refiner' tại ngân sách:", [b for b, ok in claims.items() if ok], "(chưa phải giảm FLOPs toàn mô hình)")
CHECKS.add("FLOPs được đo (không ước đoán)", "có số", f_win, f_win > 0)
'''))
    c.append(code(FINAL))
    c += footer("1. Gửi `selective_summary.csv`, `selective_flops.json`, `selective_not_run.csv`.\n2. So sánh policy *thật* (boundary/entropy/margin) với `random` và `oracle_gain_ORACLE`: chỉ khi vượt random ổn định mới nói chiến lược chọn vùng có ích.\n"
                "3. Khóa cấu hình cuối: tạo **`final_model.json`** bằng ô `create_lock` trong notebook TN3.1 (sau khi giảng viên duyệt) — **trước khi mở Test**.")
    return c
