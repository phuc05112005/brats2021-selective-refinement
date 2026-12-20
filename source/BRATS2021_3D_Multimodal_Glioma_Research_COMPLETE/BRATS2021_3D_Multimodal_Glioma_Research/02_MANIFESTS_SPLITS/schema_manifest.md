# schema_manifest.md
**`data_manifest.csv`** (từ E0): `case_id, shape, vox_ncr, vox_ed, vox_et, vox_tc, vox_wt, has_et, labels_found, split`.
**`brats2021_tar_index.csv`**: `patient_id, modality, tar_path, size_bytes, offset_data` (6.255 dòng; modality ∈ t1,t1ce,t2,flair,seg).
**`e1_full_manifest.csv`** (notebook 03): `case_id, split, status, original_shape, crop_shape, et_vox, tc_vox, wt_vox, npz_mb, max_abs_zmean, max_abs_zstd_err, image_dtype, seconds, npz_path, meta_path, error`.
