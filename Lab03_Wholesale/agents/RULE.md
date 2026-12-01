# Quy tắc

- Tự cài đặt K-means bằng NumPy; scikit-learn chỉ dùng để đối chiếu (Ward, GMM).
- Không đưa `Channel`, `Region` vào mô hình; chỉ dùng sau khi phân cụm.
- Cố định `random_state=42` để tái lập.
- Không đọc Silhouette một mình: luôn xem kích thước cụm, hồ sơ cụm và biểu đồ.
- Mọi nhận xét trong báo cáo phải khớp với số liệu thực tế của lần chạy.
