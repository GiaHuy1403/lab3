# Mô tả bài toán

Phân cụm 440 khách hàng của một nhà phân phối bán sỉ dựa trên chi tiêu hằng năm cho 6 nhóm hàng
(Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicatessen) để tìm các nhóm khách hàng có cơ cấu chi tiêu tương tự.

- Học không giám sát: không có nhãn đúng.
- `Channel` và `Region` chỉ dùng để mô tả/đối chiếu, không tham gia tính khoảng cách.
- Yêu cầu: tự cài đặt K-means bằng NumPy (không dùng `sklearn.cluster.KMeans` để huấn luyện mô hình chính).
