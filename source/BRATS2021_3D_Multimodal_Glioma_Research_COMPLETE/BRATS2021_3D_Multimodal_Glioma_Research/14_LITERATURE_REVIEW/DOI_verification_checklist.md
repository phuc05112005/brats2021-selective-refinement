# Checklist xác minh DOI / mã nguồn (cho từng dòng của `design_papers_to_verify.csv`)

Danh sách của thầy là **điểm bắt đầu cần xác minh**, không phải bằng chứng đã kiểm tra. Mỗi công trình:

- [ ] Mở `https://doi.org/<DOI>` → trang nhà xuất bản tồn tại; **tiêu đề, tác giả, năm, tạp chí khớp** với mô tả trong thiết kế.
- [ ] Ghi trạng thái xuất bản: bản phản biện / preprint / nguồn dự án (U-Mamba ghi trong thiết kế là *chưa xác minh bản phản biện*).
- [ ] Ngày xuất bản/volume: nhiều mục có năm 2026 — kiểm tra thật (đừng suy diễn).
- [ ] Có PMID/Scopus ID (nếu có).
- [ ] Dữ liệu dùng: BraTS 2021? BraTS 2023? split nào? (**không** so số liệu khác split như thể cùng điều kiện).
- [ ] Mã nguồn: URL hoạt động; commit/phiên bản; giấy phép; có trọng số/huấn luyện được không; yêu cầu GPU/VRAM.
- [ ] `code_status`: `C` (có mã xác định) · `A` (cần điều chỉnh đầu vào/trainer) · `R` (chỉ để đối chiếu, chưa có bộ mã đầy đủ) — chỉ đổi sau khi tự kiểm tra.
- [ ] `reproducibility_status`: `not_attempted` · `attempted_failed(+lý do)` · `reproduced_same_split` · `reported_only`.
- [ ] Công trình đã kết hợp **boundary + uncertainty + multimodal fusion** (BUFNet D20, Yang D21…)? → ghi rõ để **không tuyên bố novelty** chỉ vì kết hợp ba thành phần này.

Điền `doi_verified`, `code_verified`, `verified_by`, `verified_date` trong CSV. Chỉ khi `verification_status = VERIFIED` mới đưa vào bảng so sánh của paper.
