# Hướng dẫn thiết lập Kaggle

> Giao diện Kaggle thay đổi theo thời gian: nếu tên nút khác, tìm mục tương đương. Hạn mức GPU/phiên/dung lượng: **xem trang Kaggle hiện hành** (đừng dựa vào con số cũ).

## 1. Các Kaggle Dataset cần có
| Dataset (tên gợi ý) | Nội dung | Tạo từ |
|---------------------|----------|--------|
| `brats-core-src` | thư mục `brats_core/` (và có thể cả `10_SHARED_SOURCE`) | upload thủ công (mục 2) |
| BraTS 2021 TAR | `BraTS2021_Training_Data.tar` | dataset Kaggle công khai bạn đã dùng ở E0 (`dschettler8845/brats-2021-task1`); khi viết paper hãy trích dẫn nguồn chính thức của BraTS |
| `brats2021-research-manifests` | `split.csv`, `data_manifest.csv`, `brats2021_tar_index.csv`, `train_volume_thresholds.json` | output notebook 01 |
| `brats-e1-preprocessed` | `cases/`, `metadata/`, `e1_full_manifest.csv` | output notebook 03 |
| `brats-configs` | `training_budget.json`, `lock_*.json`, `final_model.json` | tạo thủ công sau khi review |
| Output các TN | `runs/<tag>/` (checkpoint, `run_record.json`) | output notebook TN (làm input cho notebook sau) |

## 2. Tạo `brats-core-src`
1. Trên máy: nén **thư mục `brats_core`** (trong `10_SHARED_SOURCE`) hoặc để nguyên thư mục.
2. Kaggle → *Datasets → New Dataset* → kéo thả thư mục → đặt tên `brats-core-src` → *Create*.
3. Mỗi khi sửa mã: *New Version* (notebook sau đó dùng phiên bản mới nhất khi bạn cập nhật Input).
Notebook tự tìm `brats_core/__init__.py` dưới `/kaggle/input` — bạn không cần `pip install`.

## 3. Chạy một notebook
1. *Code → New Notebook → File → Import Notebook* → chọn file `.ipynb`.
2. **Add Input** theo mục "Đầu vào cần Add Input" ở đầu notebook.
3. Settings → Accelerator: **GPU T4** (chỉ với notebook ghi "GPU"); Persistence/Internet: không cần Internet (đừng bật nếu không cài package).
4. *Run All* và đọc **bảng PASS/FAIL cuối notebook**.
5. *Save Version → Save & Run All (Commit)* để output được lưu bền (phiên tương tác bị xóa khi tắt).
6. Tab **Output**: tải ZIP; hoặc *New Dataset from Output* / thêm output vào dataset để notebook sau dùng làm input.

## 4. Chuyển output notebook trước thành input notebook sau
- Dataset hóa: tab Output của version đã commit → *New Dataset* (hoặc *Add to existing dataset* để tạo Version mới).
- Notebook sau: *Add Input → Your Datasets* (hoặc *Notebook Output* của phiên trước, tùy phiên bản giao diện).
- Notebook tự dò file bằng tên (`find_one`) nên không cần sửa đường dẫn. Nếu có nhiều dataset chứa cùng tên file, notebook in cảnh báo và dùng kết quả đầu tiên — **tránh attach thừa**.

## 5. Phiên dài (TN1–TN4)
- Mỗi notebook TN chỉ chạy tối đa `MAX_RUNS_THIS_SESSION` run mới (mặc định 2) rồi dừng; run đã xong được bỏ qua khi chạy lại.
- Để tiếp tục ở phiên mới: commit phiên cũ → thêm output làm input → đặt `RESUME_DIR` (đường dẫn thư mục output cũ) → chạy lại.
- Đừng tăng `MAX_RUNS_THIS_SESSION` trước khi đo thời gian/run thật ở E2 và run đầu tiên.

## 6. Dung lượng
`/kaggle/working` có giới hạn (~19,5 GB bạn đã quan sát ở E0). Notebook 03 lưu ảnh dạng float16 (ước tính ≈ một nửa float32) và kiểm tra dung lượng trống trước khi chạy.

## 7. Lỗi thường gặp → `TROUBLESHOOTING.md`
