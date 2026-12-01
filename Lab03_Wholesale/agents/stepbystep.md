# Quy trình từng bước

1. Step 0 – Định nghĩa bài toán và chiến lược đánh giá
2. Step 1–2 – Thư viện, cấu hình, nạp dữ liệu
3. Step 3 – EDA: thiếu dữ liệu, trùng lặp, phân phối (lệch phải), ngoại lệ, tương quan
4. Step 4 – Tiền xử lý: làm sạch → ln → ngoại lệ (≥ 2 đặc trưng) → Z-score
5. Step 5 – K-means tự cài đặt (`src/models/kmeans.py`)
6. Step 6 – Chọn K: Inertia/Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz
7. Step 7 – Mô hình cuối, tâm cụm về đơn vị gốc (trung bình nhân)
8. Step 8 – Hồ sơ cụm, cơ cấu chi tiêu, đối chiếu Channel/Region, PCA 2D, 3D
9. Step 9 – Gán khách hàng mới
10. Step 10 – Lưu kết quả
11. Step 11 – Tổng kết, giới hạn
12. Step 12 – So sánh tiền xử lý, Grid Search, K-means/Ward/GMM, PCA
13. Step 13 – Hội tụ và minh họa từng vòng lặp
14. Step 14 – Cách kết luận khi so sánh mô hình
