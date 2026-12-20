# Output mong đợi của notebook 01
| File | Nội dung |
|------|----------|
| `split.csv` | cột `case_id,split,has_et,vox_et,vox_wt`; SHA256 = `7c90939dc1495685ed8d84dc35f6cbfb75205fabcce8465750b28dfc98d9b75e` |
| `data_manifest.csv` | thêm `vox_ncr,vox_ed,vox_tc,labels_found,shape` (có khi tái tạo từ TAR/manifest) |
| `train_volume_thresholds.json` | `et_q1, wt_q1, tc_q1` — chỉ từ Train |
| `brats2021_tar_index.csv` | 6.255 dòng |
| `e0_recovery_report.json` | nhánh khôi phục (A/B/C), hash, ghi chú, lý do dừng nếu có |
| `content_hashes.csv` | (tùy chọn) hash voxel sau giải nén |
