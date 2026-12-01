# Phân tích thực nghiệm

Số liệu lấy từ `data/processed/` sau khi chạy `python -m src.pipeline`.

## 1. So sánh cách tiền xử lý (`variant_comparison.csv`, K-means++)

| Phiên bản | N | K=2 Silhouette | Cụm nhỏ nhất | Cụm lớn nhất | ARI với Channel |
|---|---|---|---|---|---|
| Raw_Z | 440 | 0,864 | 1 | 99,8% | −0,002 |
| Log_Z | 440 | 0,289 | 191 | 56,6% | 0,520 |
| Log_Z_Clean | 435 | 0,296 | 183 | 57,9% | 0,535 |

Silhouette của `Raw_Z` cao vì K-means chỉ tách một khách hàng cực đoan; không có giá trị nghiệp vụ.
Loại 5 ngoại lệ hầu như không đổi kết luận.

## 2. Grid Search (`grid_search_results.csv`)

Ở K = 2, mọi cấu hình (init × max_iter) cho cùng Silhouette ≈ 0,296. Ở K = 3, khởi tạo `random`
(Silhouette ≈ 0,250) khác `k-means++` (≈ 0,203): hai cực tiểu địa phương khác nhau.

## 3. So sánh thuật toán (`algorithm_comparison.csv`, K = 2)

| Thuật toán | Silhouette | Davies-Bouldin | ARI với Channel |
|---|---|---|---|
| K-means | 0,296 | 1,335 | 0,535 |
| Hierarchical (Ward) | 0,263 | 1,452 | 0,464 |
| GMM | 0,282 | 1,391 | 0,626 |

## 4. PCA (`pca_variance.csv`)

Hai thành phần đầu giữ khoảng 70,1% phương sai; bốn thành phần giữ khoảng 92,1%.
