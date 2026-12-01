# Kết quả Run `20261127_231252`

- Số khách hàng gốc: **440**; loại ngoại lệ (≥ 2 đặc trưng): **5**; dùng để phân cụm: **435**.
- K được chọn theo Silhouette: **2** (Silhouette = 0.2956, Davies-Bouldin = 1.3348, Inertia = 1799.21).
- ARI giữa cụm và `Channel`: **0.535**.

## Hồ sơ cụm (z-score trung bình trong không gian ln)

- **Cluster 0** (183 khách, 42.1%): chi tiêu cao: Milk, Grocery, Detergents_Paper
- **Cluster 1** (252 khách, 57.9%): chi tiêu thấp: Milk, Grocery, Detergents_Paper

## Bảng chọn K

|   K |   Inertia |   N_iter |   Silhouette |   Calinski_Harabasz |   Davies_Bouldin |   Min_cluster_size |   Max_cluster_pct |
|----:|----------:|---------:|-------------:|--------------------:|-----------------:|-------------------:|------------------:|
|   2 |   1799.21 |        5 |       0.2956 |            195.127  |           1.3348 |                183 |           57.931  |
|   3 |   1541.74 |       12 |       0.2032 |            149.664  |           1.4492 |                117 |           37.4713 |
|   4 |   1361.23 |       12 |       0.1839 |            131.798  |           1.573  |                 77 |           29.4253 |
|   5 |   1277.21 |       12 |       0.1982 |            112.177  |           1.5614 |                 35 |           32.4138 |
|   6 |   1163.07 |       11 |       0.1887 |            106.74   |           1.5109 |                 32 |           26.2069 |
|   7 |   1068.57 |       32 |       0.1877 |            102.899  |           1.4408 |                 26 |           22.2989 |
|   8 |   1039.96 |       15 |       0.1829 |             92.0928 |           1.4387 |                  8 |           21.8391 |
