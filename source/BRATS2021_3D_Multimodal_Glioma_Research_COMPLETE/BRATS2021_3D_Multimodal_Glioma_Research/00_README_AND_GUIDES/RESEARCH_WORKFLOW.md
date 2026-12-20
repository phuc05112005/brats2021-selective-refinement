# Quy trình nghiên cứu (cổng chất lượng)

```
E0 (split khóa) → E1 pilot ✔ → E1 full → E2 (khả thi, đo GPU) → [training_budget.json]
 → TN1.1 backbone → TN1.2 context → TN1.3 refinement → TN2.1 fusion → TN2.2 MRI guidance
 → TN2.3 uncertainty → TN2.4 selective refinement → [final_model.json: KHÓA]
 → TN3 (benchmark, ablation, robustness, external, metrics/cost) → TN4 (đa seed, thống kê) → TN5 (XAI, lỗi) → Final report → luận văn + paper
```

## Quy tắc chọn cấu hình (thiết kế)
- Sàng lọc seed **11** trên **Validation**; xếp hạng theo mDSC trung bình; chênh ≤ 0,002 → ưu tiên mHD95 thấp hơn → rồi VRAM thấp hơn (`experiment.rank_candidates`).
- **Top-2 + control** được xác nhận bằng seed 11, 23, 47 (`RUN_CONFIRM`).
- `selection_*.json` chỉ là *đề xuất*; bạn (và giảng viên) tạo `lock_*.json` sau khi duyệt — notebook không tự chọn thay.

## Cổng "mở Test"
Test chỉ được mở sau khi `final_model.json` ghi: kiến trúc, checkpoint + SHA256, loss, inference (patch, overlap), TTA, hậu xử lý, chỉ số, và bằng chứng chọn từ Validation. Mọi notebook TN3–TN5 gọi `lock.verify_lock`; checkpoint bị sửa sau khóa ⇒ từ chối chạy.

## Thống kê (TN4)
1. Metric theo **bệnh nhân**. 2. Trung bình các seed **trong** bệnh nhân. 3. Δ = Ours − Baseline cùng bệnh nhân. 4. Bootstrap **bệnh nhân** (2.000–10.000 lần) → CI 95%. 5. Wilcoxon signed-rank. 6. Hiệu chỉnh Holm. 7. Effect size (d_z, rank-biserial).
Hai endpoint chính (khóa trước khi mở Test): **mDSC** và **NSD ET** (1 mm, giả định Q6) trên bệnh nhân có nhãn ET. Không dùng voxel hay (seed×bệnh nhân) làm mẫu độc lập.

## Không được làm
Chia lại split · train bằng Val/Test · chọn ngưỡng/siêu tham số trên Test · dùng GT trong inference (trừ oracle có nhãn rõ) · gộp số liệu từ bài báo khác vào bảng như thể tự chạy · tuyên bố "reproduced" khi chưa chạy · tuyên bố novelty trước khi hoàn thành tổng quan tài liệu (BUFNet, SegMamba-V2 và các công trình tương tự đã có ý tưởng gần).
