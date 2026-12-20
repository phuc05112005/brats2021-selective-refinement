# schema_split.md — `split.csv`
Cột (đúng thứ tự E0): `case_id, split, has_et, vox_et, vox_wt`
- `case_id`: `BraTS2021_xxxxx` (duy nhất, 1.251 dòng)
- `split`: `train` (1000) | `val` (125) | `test` (126)
- `has_et`: 1 nếu có voxel ET (1.218 ca), 0 nếu ET rỗng (33 ca)
- `vox_et`, `vox_wt`: số voxel ET và WT trong SEG gốc
Ghi bằng `DataFrame.to_csv(index=False)`; SHA256 của **byte file** phải khớp hằng số khóa.
