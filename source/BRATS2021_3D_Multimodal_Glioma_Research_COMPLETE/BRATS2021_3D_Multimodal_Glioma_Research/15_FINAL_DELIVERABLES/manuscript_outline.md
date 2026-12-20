# Dàn ý paper (khung — nội dung chỉ điền khi có bằng chứng)
1. Abstract — vấn đề, phương pháp, **kết quả thật**, hạn chế.
2. Introduction — ET/TC nhỏ, biên mờ, nhu cầu biết khi nào dự đoán không tin cậy; đóng góp **chỉ gồm những gì có số liệu**.
3. Related Work — dựa trên `literature.csv` đã xác minh; đối chiếu BUFNet, SegMamba-V2, các công trình boundary/uncertainty/fusion/missing-modality; nêu rõ khác biệt thực chất.
4. Methodology — backbone, context, fusion, refiner + gate, uncertainty, selective refinement, loss, protocol huấn luyện.
5. Experimental Setup — BraTS 2021, split khóa, tiền xử lý, metric (Dice, HD95, NSD, calibration, error detection), phần cứng, seed.
6. Results — Table 2 (TN1), 3 (TN2), 4 (benchmark; ghi nguồn từng dòng), 5 (ablation), 6 (robustness), 7 (external), 8 (đa seed mean±SD), 9 (thống kê), 10 (hiệu quả tính toán); Fig. 1–5.
7. Discussion — phân tích lỗi (cả ca thất bại), uncertainty có dự báo lỗi không, refinement có sửa đúng chỗ không.
8. Limitations — nguồn lực, số seed, phụ thuộc split, external, chưa xác nhận lâm sàng.
9. Conclusion · 10. References (chỉ DOI đã xác minh).
