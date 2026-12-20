# CHANGELOG

## 0.1.0 — bản đầu của bộ pipeline
- Thêm `brats_core` (10_SHARED_SOURCE): nhãn, split khóa SHA256, tiền xử lý + **khôi phục không gian**, lấy mẫu patch tâm-u, loss, metric, sliding-window, backbone/context/fusion/refiner, uncertainty, selective refinement, thống kê, runner, lock mô hình cuối.
- 19 notebook theo thứ tự chạy (E0 → Final report).
- 130+ unit/integration test trên dữ liệu **synthetic** (CPU).
- Sửa so với roadmap ChatGPT: **M6 = T2 + FLAIR** (theo thiết kế của thầy); sửa SHA256 split 64 ký tự (xem OPEN_QUESTIONS Q1).
- E2 mới **không chia ngẫu nhiên lại pilot**; chỉ dùng ca `train` từ `split.csv` khóa.
- Lấy mẫu patch: 50% tâm voxel u / 50% ngẫu nhiên trong não (thay center-crop 96³ cố định).
