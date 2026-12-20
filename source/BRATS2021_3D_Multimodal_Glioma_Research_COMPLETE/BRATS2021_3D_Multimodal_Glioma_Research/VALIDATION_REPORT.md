# VALIDATION REPORT

**Phạm vi:** đây là báo cáo kiểm tra *phần mềm* (code đúng chưa, luồng có chạy không). **Không có kết quả nghiên cứu nào** (Dice/HD95…) trong gói này; chưa huấn luyện trên GPU và chưa đọc dữ liệu BraTS thật ngoài 20 ca pilot bạn đã gửi.

## 1. Kiểm tra tĩnh (`15_FINAL_DELIVERABLES/tools/validate_project.py`) — PASS
- 19/19 notebook: parse JSON/nbformat hợp lệ, thứ tự ô, **cú pháp Python từng ô** (đã bỏ magic), **không có tên biến chưa định nghĩa** (pyflakes), mọi `from brats_core… import …` trỏ tới tên có thật, không hardcode đường dẫn máy phát triển, tên artifact giữa các notebook nhất quán, không notebook nào dùng biến của notebook khác (mỗi notebook tự nạp lại từ file).
- Mọi notebook có: ô cấu hình đường dẫn ở đầu, kiểm tra môi trường (Python/PyTorch/CUDA/GPU/RAM/đĩa), kiểm tra đầu vào, bảng cuối *Check name / Expected / Actual / PASS-FAIL*, xuất artifact + `artifact_manifest.csv` (SHA256) + ZIP.

## 2. Unit/integration test (`12_TESTS`, `python -m pytest 12_TESTS`) — 117 PASS
Dữ liệu **synthetic**, CPU. Chi tiết: `TEST_RESULTS.txt`. Các nhóm: nhãn 0/1/2/4↔0/1/2/3; split khóa + leakage guard; **round-trip hình học** (crop → canonical → native cho 9 hướng trục + affine xiên, khôi phục *chính xác tuyệt đối*); metric với mask nhân tạo (Dice/HD95/NSD/ASSD/lesion/ET rỗng/calibration/error-detection); sampler 50% tâm-u; backbone/context/fusion/refiner/gate/guidance; selective refinement (cube 32³, halo 8, ngân sách top-K); sliding window tái dựng nhãn chính xác; TTA; thống kê (Holm, bootstrap, Wilcoxon, trung bình seed trong bệnh nhân); runner (resume, NOT_RUN, căn cột CSV); khóa mô hình cuối và chặn Test; training smoke end-to-end (R0/R1/R3/R5) trên CPU.

## 3. Kiểm tra trên **20 ca pilot thật** của bạn (E1 pilot)
| Kiểm tra | Kết quả |
|----------|---------|
| Khôi phục `seg` + 4 kênh về shape gốc trong metadata, nhãn ⊂ {0,1,2,4} | 20/20 |
| Chạy lại `preprocess_case` trên dữ liệu đã khôi phục → crop, nhãn, ảnh trùng pilot E1 | 20/20 (|Δ ảnh| ≤ 3,8·10⁻⁶) |
| Lưu float16: sai số tuyệt đối lớn nhất | 0,0039 (Z-score) |
| Z-score trên foreground | |mean| ≤ 1,8·10⁻⁶; |std−1| ≤ 3,6·10⁻⁷ |
| Center-crop cố định có bỏ sót u không (20 ca) | patch 96³: 30% ca giữ <50% ET, 5% ca giữ 0 voxel ET; patch 64³: 95% và 25% → cần sampler 50% tâm-u |

## 4. Harness chạy thật các ô notebook trên TAR **synthetic** (CPU, tham số thu nhỏ) — `tools/smoke_notebooks.py`
Chạy *đúng code của các ô notebook* trong cây `/kaggle/...` giả. Mục đích: chứng minh luồng code + nối đầu ra→đầu vào chạy được. GPU-check luôn FAIL vì không có GPU; một số kiểm tra số lượng FAIL có chủ đích vì dữ liệu giả (vd. "ET rỗng = 33" chỉ đúng với BraTS thật; "126 ca Test" vì harness chỉ đánh giá 6 ca).
| Notebook | Kết quả harness |
|----------|-----------------|
| 01 E0 (nhánh C: dựng lại từ TAR; nhánh A: split có sẵn) | chạy hết; hash tái tạo khớp hash tính độc lập; FAIL duy nhất = hằng số 33 ca ET rỗng (chỉ đúng với dữ liệu thật) |
| 02 E1 pilot validation (**dữ liệu thật 20 ca**) | **PASS toàn bộ 19 kiểm tra** |
| 03 E1 full (1.251 ca synthetic) | chạy hết; thể tích ET/WT khớp split 100%; FAIL duy nhất = kiểm tra dung lượng đĩa của sandbox (check hoạt động đúng) |
| 04 E2 (CPU, thu nhỏ) | chạy hết; khôi phục GT == SEG gốc đọc từ TAR (PASS); các kiểm tra GPU/overfit FAIL như dự kiến (không GPU, 6 bước) |
| 05–09 TN1.1–TN2.2 | chạy hết (B2–B6, C5 ghi `NOT_RUN` có lý do; B1/C0–C4/R/F/M chạy thật 4 bước) |
| 10–11 TN2.3–TN2.4 | chạy hết |
| 12–16 TN3.1–TN3.5 | chạy hết (TN3.4: không có dataset external → FAIL đúng thiết kế) |
| 17–18 TN4, TN5 | chạy hết |
| 19 Final report | chạy hết; báo thiếu thí nghiệm đúng như thực tế |

## 5. Lỗi thật đã bắt được nhờ test (đã sửa)
Cột `keys` trùng tên hàm pandas (NB02); công thức QC Z-score loại sai voxel z=0 (NB03); lấy mẫu patch/`patch_retention` quá chậm; **`results.csv` bị lệch cột khi trộn dòng `completed` và `NOT_RUN`** (runner); ranking gộp nhầm các biến thể siêu tham số (λ, band, kernel); `create_lock` nhận config thiếu khóa kiến trúc (giờ bắt buộc 5 khóa); NB12 lỗi `fillna` trên chuỗi; hai bản định nghĩa `load_run_model` xung đột.

## 6. CHƯA thể thực hiện ở đây
- Huấn luyện/suy luận trên **GPU T4**, đo VRAM/thời gian thật, mọi kết quả trên BraTS thật.
- B2/B3 qua MONAI (MONAI không import được với PyTorch của sandbox) → **chưa được thử**; B4–B6 (MedNeXt, nnU-Net v2), S07–S17, C5 (Mamba), R6/U5 (OOF): không cài, ghi `NOT_RUN`.
- Dataset external, DOI/mã nguồn 36 công trình (`14_LITERATURE_REVIEW`: toàn bộ `UNVERIFIED`).

## 7. Rủi ro còn lại
1. Chạy lần đầu trên Kaggle có thể lộ vấn đề môi trường (phiên bản MONAI/PyTorch, quyền đọc TAR, tốc độ đọc đĩa) — luôn chạy theo thứ tự và gửi lại `checks.json` khi FAIL.
2. Chi phí GPU của TN1–TN4 rất lớn; mọi ước lượng trong notebook phải dựa trên số đo ở E2 (OPEN_QUESTIONS Q19).
3. Điểm chưa rõ về thiết kế: xem `OPEN_QUESTIONS.md` (đặc biệt Q1, Q6, Q8, Q9, Q10).
