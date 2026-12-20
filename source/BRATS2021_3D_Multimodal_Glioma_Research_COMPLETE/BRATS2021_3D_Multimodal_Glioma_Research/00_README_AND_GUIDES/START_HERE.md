# START HERE — 10 bước đầu tiên

1. Đọc `README.md` (5 phút) và `OPEN_QUESTIONS.md` (đặc biệt Q1, Q6, Q9, Q19).
2. Giải nén ZIP. **Không** cần đưa dữ liệu BraTS vào ZIP.
3. Tạo Kaggle Dataset **`brats-core-src`** từ thư mục `10_SHARED_SOURCE/` (xem `KAGGLE_SETUP_GUIDE.md` mục 2).
4. Chuẩn bị Dataset BraTS (TAR) trên Kaggle và dataset chứa output E0 cũ của bạn (nếu có `brats2021_tar_index.csv`).
5. Import `01_E0_DATA_AUDIT/BRATS_E0_Recovery_and_Validation.ipynb` lên Kaggle → Add Input (`brats-core-src`, TAR, manifest cũ) → **Run All**.
6. Mục tiêu notebook 1: có `split.csv` với SHA256 = `7c90939dc1495685ed8d84dc35f6cbfb75205fabcce8465750b28dfc98d9b75e`. Nếu không khớp → **dừng**, gửi `e0_recovery_report.json`.
7. Tạo Dataset `brats2021-research-manifests` (Version mới) từ output; **commit `split.csv` vào git**.
8. Chạy notebook 2 (kiểm chứng pilot) → notebook 3 (tiền xử lý toàn bộ, khoảng 1 giờ theo ước tính từ pilot) → notebook 4 (E2, bật GPU T4).
9. Gửi lại cho người review: `checks.json`, `e2_summary.json`, `e2_vram_profile.csv` từ notebook 4.
10. Chỉ sau khi E2 PASS và `training_budget.json` được giảng viên xác nhận mới bắt đầu TN1.

**Điều tuyệt đối không làm:** chia lại split; huấn luyện bằng ca Val/Test; mở Test để chọn cấu hình; điền số vào bảng khi chưa chạy.
