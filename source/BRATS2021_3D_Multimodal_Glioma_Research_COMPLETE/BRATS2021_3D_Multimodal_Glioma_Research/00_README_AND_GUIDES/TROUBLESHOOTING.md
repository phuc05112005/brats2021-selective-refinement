# Troubleshooting
| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|-------------|------------------------|------------|
| `ImportError: Không tìm thấy brats_core` | chưa Add Input `brats-core-src` | tạo dataset (KAGGLE_SETUP_GUIDE §2) và Add Input |
| `SplitError: split.csv ... SHA256 mismatch` | file bị sửa / sai phiên bản / tái tạo từ manifest khác | **dừng**; chạy notebook 01 và đọc `e0_recovery_report.json`; kiểm tra phiên bản `scikit-learn`/`pandas`; không đổi hằng số hash cho khớp |
| `SplitError: LEAKAGE GUARD` | truyền ca val/test vào tập train | sửa danh sách ca (chỉ `splits.ids_of(df,"train")`) |
| `FileNotFoundError: training_budget.json` | chưa qua cổng E2 | chạy E2, review `training_budget_PROPOSAL.json`, tạo file |
| `PermissionError: TEST BỊ KHÓA` | chưa có/không hợp lệ `final_model.json` hoặc checkpoint đã đổi | tạo lại lock sau khi giảng viên duyệt; không sửa checkpoint |
| `CUDA out of memory` | patch quá lớn / AMP tắt | giảm patch (64³), bật AMP, `grad_accum`; ghi `OOM` như kết quả đo ở E2 |
| `ComponentUnavailable: ... MONAI` | MONAI không tương thích bản PyTorch của Kaggle | cài phiên bản MONAI phù hợp; nếu không được, run ghi `NOT_RUN` (hợp lệ) |
| `ComponentUnavailable: C5 requires mamba_ssm` | thiếu kernel CUDA | bình thường; C5 là nhánh có điều kiện |
| `ComponentUnavailable: selective refinement with F5` | F5 dùng token pooling toàn cục | chọn F khác cho selective refinement (OPEN_QUESTIONS Q10) |
| `NaN` trong cột metric của dòng `NOT_RUN` | đúng thiết kế | không phải lỗi; đọc cột `reason` |
| Notebook dừng giữa chừng vì hết 12h | phiên dài | chạy lại với `RESUME_DIR`; run xong được bỏ qua |
| ET Dice = 0 ở ca ET rỗng | quy ước (một bên rỗng → 0, bên rỗng cả hai → 1) | xem cờ `penalized_ET`; báo cáo cả bản loại ca ET rỗng |
