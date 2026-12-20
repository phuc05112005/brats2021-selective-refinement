# BRATS2021 — 3D Multimodal MRI Glioma Segmentation: research pipeline

Bộ pipeline nghiên cứu bám **tài liệu thiết kế của giảng viên** (`Thiet_ke_thi_nghiem_Phan_doan_u_nao_3D_14.12.2026`): dữ liệu BraTS 2021 (1.251 bệnh nhân), nhãn 0/1/2/4 → 0/1/2/3, vùng ET ⊂ TC ⊂ WT, split cố định theo bệnh nhân (1000/125/126, seed 42), thí nghiệm TN1–TN5.

## Bạn nhận được gì
- `10_SHARED_SOURCE/brats_core/` — mã dùng chung (đã kiểm thử).
- **19 notebook** theo thứ tự chạy (đặt trong thư mục giai đoạn tương ứng) — `NOTEBOOK_EXECUTION_ORDER.md`.
- Tài liệu hướng dẫn, mẫu bảng kết quả (rỗng), công cụ rà soát tài liệu, checklist tái lập.

## Những gì ĐÃ và CHƯA được kiểm chứng (đọc kỹ)
| | Trạng thái |
|---|---|
| Unit/integration test trên dữ liệu **synthetic** (CPU): nhãn, split/leakage guard, round-trip hình học, metric, loss, backbone/context/fusion/refiner, selective refinement, thống kê, runner, lock | ✅ xem `VALIDATION_REPORT.md`, `TEST_RESULTS.txt` |
| Khôi phục không gian + tiền xử lý **trên 20 ca pilot thật** của bạn: khôi phục về shape gốc, tiền xử lý lại khớp E1 (20/20) | ✅ |
| Notebook 01–05 (và chuỗi TN1.2–TN2.2) chạy hết các ô trên dữ liệu synthetic ở CPU (harness cục bộ) | ✅ chỉ chứng minh **luồng code** chạy được |
| Huấn luyện thật trên GPU T4, VRAM/thời gian thật, kết quả Dice/HD95 trên BraTS thật | ❌ **chưa** — bạn sẽ chạy trên Kaggle |
| B4–B6 (MedNeXt, nnU-Net v2), S07–S17, C5 (Mamba), R6/U5 (OOF) | ❌ chưa cài/chạy; notebook ghi `NOT_RUN` + lý do |
| Dataset external (BraTS-Africa, UCSF-PDGM), giấy phép, nhãn | ❌ cần bạn tải và xác minh |
| 36 DOI/mã nguồn trong thiết kế | ❌ chưa xác minh (`14_LITERATURE_REVIEW`) |

**Không có số liệu nghiên cứu nào trong gói này.** Mọi bảng kết quả là template rỗng.

## Nguyên tắc cứng (được code ép buộc)
1. `split.csv` chỉ hợp lệ khi SHA256 = `7c90939dc1495685ed8d84dc35f6cbfb75205fabcce8465750b28dfc98d9b75e` (`splits.verify_split_file`); không có thì **dừng**.
2. Huấn luyện chỉ nhận ca `train` (`PatchDataset` ném lỗi nếu có ca val/test).
3. Test chỉ mở sau khi có `final_model.json` đã khóa + SHA256 checkpoint (`lock.verify_lock`, `run_experiment(eval_split="test")` bị chặn).
4. Hàm oracle (`ORACLE_*`, `U6`) từ chối chạy nếu không bật cờ phân tích tường minh.
5. Thành phần không chạy được → `NOT_RUN` kèm lý do (không bao giờ ghi số giả).
6. Đơn vị thống kê = bệnh nhân; seed được trung bình trong bệnh nhân trước khi so sánh.

## Cấu trúc
Xem `ZIP_MANIFEST.txt`. Bắt đầu từ `START_HERE.md`.
Mục tiêu tạp chí (MedIA / IEEE TMI) là định hướng chất lượng, **không phải cam kết** được chấp nhận; phạm vi và nguồn lực xem `OPEN_QUESTIONS.md` Q19.
