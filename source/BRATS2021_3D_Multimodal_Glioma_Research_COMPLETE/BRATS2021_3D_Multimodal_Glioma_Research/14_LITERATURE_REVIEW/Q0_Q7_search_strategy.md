# Chiến lược tìm kiếm Q0–Q7 (theo thiết kế của giảng viên, mục 2.5)

Chạy **trước khi khóa TN1** trên **PubMed, Scopus, Web of Science, IEEE Xplore**. Mỗi truy vấn = `Q0 AND Qk` (k=1..7), cộng riêng `Q0`.
Với mỗi lần tìm ghi: ngày tìm, cơ sở dữ liệu, chuỗi truy vấn đã dùng, **số bản ghi**, số bản ghi sau khử trùng (DOI + tiêu đề), lý do loại.

| Mã | Chuỗi truy vấn |
|----|----------------|
| Q0 | (glioma OR "brain tumor" OR BraTS) AND (MRI OR "magnetic resonance") AND segmentation AND (3D OR volumetric OR multimodal) |
| Q1 | (U-Net OR nnU-Net OR CNN OR residual OR ConvNeXt OR "large kernel") |
| Q2 | (transformer OR attention OR Mamba OR "state space") |
| Q3 | (fusion OR modality OR multimodal OR "missing modality") |
| Q4 | (uncertainty OR calibration OR confidence OR "error detection") |
| Q5 | (boundary OR contour OR surface OR Hausdorff OR refinement OR cascade) |
| Q6 | (generalization OR external OR robustness OR "domain shift" OR "small lesion") |
| Q7 | (diffusion OR foundation OR SAM OR pretraining OR explainability) |

Cú pháp từng CSDL khác nhau (PubMed `[tiab]`, Scopus `TITLE-ABS-KEY(...)`, WoS `TS=(...)`, IEEE `"All Metadata"`): điều chỉnh cú pháp nhưng **giữ nguyên khái niệm**, và ghi lại chuỗi thực tế đã chạy vào `search_log.csv`.

Khoảng thời gian: ưu tiên 2021 → 14/12/2026 (theo thiết kế) + các phương pháp nền trước 2021. Ưu tiên bài phản biện; ghi riêng preprint/nguồn dự án.
Công cụ này **không tự tạo bài báo, DOI hay PMID**. Danh sách 36 công trình của thầy nằm ở `design_papers_to_verify.csv` ở trạng thái `UNVERIFIED`.
