# Thứ tự chạy notebook

Mỗi notebook kết thúc bằng bảng **Check name / Expected / Actual / PASS-FAIL**. **Không sang notebook kế tiếp khi tổng thể còn FAIL.**
Cột "Gate" = điều kiện bắt buộc trước khi chạy notebook đó.

| # | Notebook (thư mục) | GPU | Cần Add Input | Output chính (tải ZIP + tạo Dataset Version) | Gate |
|---|--------------------|-----|---------------|----------------------------------------------|------|
| 1 | `BRATS_E0_Recovery_and_Validation` (01_E0_DATA_AUDIT) | không | `brats-core-src`; TAR **hoặc** split/manifest cũ | `split.csv` (SHA256 khớp), `data_manifest.csv`, `train_volume_thresholds.json`, `brats2021_tar_index.csv` | — |
| 2 | `BRATS_E1_Preprocessing_Pilot_Validation` (03_E1_PREPROCESSING) | không | core-src, pilot E1 (20 ca), manifests | báo cáo kiểm chứng pilot, round-trip khôi phục không gian, đo float16 + tốc độ đọc | #1 PASS |
| 3 | `BRATS_E1_Full_Preprocessing` | không | core-src, TAR, manifests | `cases/*.npz`, `metadata/*.json`, `e1_full_manifest.csv` → **Dataset `brats-e1-preprocessed`** | #1 PASS, #2 PASS |
| 4 | `BRATS_E2_Training_Pilot` (04_E2_TRAINING_PILOT) | **T4** | core-src, `brats-e1-preprocessed`, manifests | `e2_summary.json`, `e2_vram_profile.csv`, `training_budget_PROPOSAL.json` | #3 PASS (1251/1251) |
| – | *(thủ công)* | | | Xem `PROPOSAL` với giảng viên → tạo **`training_budget.json`** → Dataset `brats-configs` | #4 PASS |
| 5 | `BRATS_TN1_1_Backbone_Search` (05_TN1_COMPONENT_SEARCH) | T4 | + `brats-configs` | `results.csv`, `selection_TN1_1.json`, `cost_table.csv` | `training_budget.json` |
| – | *(thủ công)* | | | Xác nhận top-2 + control (3 seed), tạo `lock_TN1_1.json` | giảng viên duyệt |
| 6 | `BRATS_TN1_2_Context_Search` | T4 | + `lock_TN1_1.json` | `selection_TN1_2.json`, bảng chi phí | lock TN1.1 |
| 7 | `BRATS_TN1_3_Refinement_Search` | T4 | + `lock_TN1_2.json` | `selection_TN1_3.json`, chẩn đoán gate, nhóm ET nhỏ/rỗng | lock TN1.2 |
| 8 | `BRATS_TN2_1_Fusion_Search` (06_TN2_…) | T4 | + `lock_TN1_3.json` | `selection_TN2_1.json`, trọng số modality F3 | lock TN1.3 |
| 9 | `BRATS_TN2_2_MRI_Modality_Guidance` | T4 | + `lock_TN2_1.json` | `selection_TN2_2.json` (M0–M8) | lock TN2.1 |
| 10 | `BRATS_TN2_3_Uncertainty_Evaluation` | T4 | + `lock_TN2_2.json` + checkpoint run | AUROC/AUPRC/ECE/AURC theo U1–U6 | lock TN2.2 |
| 11 | `BRATS_TN2_4_Selective_Refinement` | T4 | + `lock_TN2_2.json` + checkpoint | bảng chiến lược × ngân sách cube | lock TN2.2 |
| – | *(thủ công)* | | | Giảng viên duyệt cấu hình **Ours** → tạo `final_model.json` (ô `create_lock` trong notebook 12) **trước khi mở Test** | duyệt |
| 12 | `BRATS_TN3_1_Benchmark` (07_TN3_…) | T4 | + `final_model.json` + checkpoint | `benchmark_results.csv`, `benchmark_registry.csv` | **final_model.json hợp lệ** |
| 13 | `BRATS_TN3_2_Ablation` | T4 | + `final_model.json` | `ablation_results.csv` (A0–A10; dòng không áp dụng bị loại) | khóa |
| 14 | `BRATS_TN3_3_Robustness_and_Missing_Modality` | T4 | + `final_model.json` | stress test + retrain modality | khóa |
| 15 | `BRATS_TN3_4_External_Testing` | T4 | + dataset external (tự xác minh giấy phép) | `external_results.csv` | khóa |
| 16 | `BRATS_TN3_5_Additional_Metrics_and_Compute` | T4 | + `final_model.json` | calibration, error detection, lesion, params/FLOPs/VRAM/latency | khóa |
| 17 | `BRATS_TN4_MultiSeed_Statistics` (08_TN4_…) | T4 | + `final_model.json` | `seed_results.csv`, `bootstrap_ci.csv`, `statistical_tests.csv` | khóa |
| 18 | `BRATS_TN5_XAI_and_Error_Analysis` (09_TN5_…) | T4 | + `final_model.json` | IG/Grad-CAM/Occlusion, error maps, case studies | khóa |
| 19 | `BRATS_Final_Reproducibility_Report` (15_FINAL_DELIVERABLES) | không | các output đã chạy | bảng hoàn thành thực nghiệm (chạy/chưa chạy), kiểm tra hash | — |

Ghi chú:
- Notebook 5–11 chạy từng phần: mỗi phiên chạy tối đa `MAX_RUNS_THIS_SESSION` cấu hình mới rồi dừng; chạy lại (đưa output phiên trước làm input, đặt `RESUME_DIR`) để tiếp tục — không train lại run đã xong.
- Sàng lọc seed 11; **xác nhận top-2 + control bằng seed 11, 23, 47** (`RUN_CONFIRM = True`).
- Mô hình/thành phần không chạy được (B4–B6, C5 khi thiếu `mamba_ssm`, R6/U5 khi chưa có OOF…) được ghi **`NOT_RUN` kèm lý do**, không có số liệu giả.
