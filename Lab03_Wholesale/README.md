# LAB 03 – WHOLESALE CUSTOMER SEGMENTS

## 1. Giới thiệu

Dự án thực hiện bài toán **phân khúc khách hàng bán sỉ (Customer Segments)** bằng thuật toán K-means tự cài đặt với NumPy, bám theo cấu trúc và cách trình bày của Lab03.

Dữ liệu là *Wholesale Customers Data Set* (UCI): chi tiêu hằng năm của **440 khách hàng** một nhà phân phối ở Bồ Đào Nha cho 6 nhóm hàng. Đây là bộ dữ liệu của notebook Kaggle tham khảo *Customer Segments*.

### Đặc trưng sử dụng

| Cột | Vai trò |
|---|---|
| `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicatessen` | Đặc trưng phân cụm (chi tiêu hằng năm) |
| `Channel` (1 = Horeca, 2 = Retail) | Chỉ để **đối chiếu** cụm sau khi phân cụm |
| `Region` (1 = Lisbon, 2 = Oporto, 3 = Other) | Chỉ để mô tả cụm |

> Cột `Delicassen` (tên gốc UCI) được đổi thành `Delicatessen`.

## 2. Cấu trúc dự án

```text
Lab03_Wholesale/
├── agents/                         # Mô tả bài toán và quy trình
├── config.yaml                     # Cấu hình dữ liệu, tiền xử lý, K-means
├── data/
│   ├── raw/wholesale_customers.csv # Dữ liệu gốc (440 dòng)
│   └── processed/                  # Dữ liệu đã xử lý và bảng kết quả
├── docs/
│   ├── images/                     # Hình trực quan hóa chính
│   └── results_summary.md          # Tóm tắt kết quả của lần chạy gần nhất
├── logs/
├── models/                         # best_kmeans.pkl
├── notebooks/
│   ├── Lab03_Wholesale.ipynb       # Notebook báo cáo (Step 0 → 14)
│   └── lab03_outputs/              # File CSV/PNG do notebook xuất
├── reports/
│   ├── figures/wholesale_customers/<Run_ID>/
│   │   ├── 01_eda/  02_preprocessing/  03_training/
│   │   └── 04_evaluation/  05_extended/
│   └── metrics_summary.csv
├── src/
│   ├── models/kmeans.py            # K-means tự cài đặt bằng NumPy
│   ├── utils.py                    # Config, Silhouette, CH, DB, ARI (NumPy)
│   ├── eda.py                      # Khám phá dữ liệu
│   ├── preprocess.py               # Làm sạch, ln, ngoại lệ, Z-score
│   ├── train.py                    # Huấn luyện và chọn K
│   ├── evaluate.py                 # Hồ sơ cụm, đối chiếu Channel, PCA
│   ├── experiments.py              # So sánh tiền xử lý, Grid Search, thuật toán
│   ├── predict.py                  # Dự đoán cụm khách hàng mới
│   └── pipeline.py                 # Điều phối toàn bộ quy trình
├── tests/                          # Unit tests
├── requirements.txt
└── README.md
```

## 3. Cài đặt và chạy

```bash
pip install -r requirements.txt

# Chạy toàn bộ pipeline (EDA → tiền xử lý → huấn luyện → đánh giá → thực nghiệm)
python -m src.pipeline

# Chạy unit tests
python -m unittest discover -s tests -t .

# Mở notebook báo cáo
jupyter notebook notebooks/Lab03_Wholesale.ipynb
```

Dự đoán cho khách hàng mới (sau khi đã chạy pipeline):

```python
from src.predict import predict_customer
predict_customer({"Fresh": 15000, "Milk": 1500, "Grocery": 2000,
                  "Frozen": 4000, "Detergents_Paper": 300, "Delicatessen": 900})
```

## 4. Quy trình xử lý

1. **EDA:** không thiếu dữ liệu, không trùng lặp; chi tiêu **lệch phải mạnh** (skew 2,6 đến 11) và có nhiều ngoại lệ trên thang gốc.
2. **Tiền xử lý:** ln → phát hiện ngoại lệ Tukey (1.5 × IQR) trên thang ln, chỉ loại khách hàng lệch ở **≥ 2 đặc trưng** (5 khách) → Z-score.
3. **K-means tự cài đặt:** K = 2..8, khởi tạo K-means++, chọn K theo Silhouette.
4. **Đánh giá:** Silhouette, Davies-Bouldin, Calinski-Harabasz, hồ sơ cụm, ARI so với `Channel`, PCA 2D để vẽ.
5. **Mở rộng:** so sánh 3 cách tiền xử lý, Grid Search (K × init × max_iter), K-means vs Ward vs GMM, hội tụ.

## 5. Kết quả chính

| Mục | Kết quả |
|---|---|
| Khách hàng dùng để phân cụm | 435 (loại 5 ngoại lệ) |
| K được chọn (Silhouette) | **2** (Silhouette ≈ 0,296; Davies-Bouldin ≈ 1,335) |
| Cluster 0 (183 khách, 42%) | Milk, Grocery, Detergents_Paper cao; khoảng 73% là Retail |
| Cluster 1 (252 khách, 58%) | Fresh cao, Milk/Grocery/Detergents_Paper thấp; khoảng 97% là Horeca |
| ARI cụm so với `Channel` | ≈ 0,535 |

Lưu ý khi đọc kết quả:

- Silhouette cao nhất chỉ ≈ 0,3: cấu trúc cụm **có nhưng không tách biệt rõ**; dữ liệu giống một đám mây liên tục với hai vùng đậm đặc hơn.
- Với dữ liệu gốc không lấy ln (`Raw_Z`), K = 2 có Silhouette ≈ 0,86 nhưng chỉ cô lập **1 khách hàng** (cụm còn lại chiếm 99,8%): chỉ số "đẹp giả". Luôn đọc chỉ số cùng kích thước cụm.
- Với K ≥ 3, cách khởi tạo (random hay K-means++) cho nghiệm khác nhau; nên chạy nhiều lần.
- K-means, Ward và GMM cho kết luận nhất quán ở K = 2.

## 6. Giới hạn

- Chỉ có chi tiêu hằng năm; không có tần suất mua, thời gian hay khối lượng.
- Silhouette thấp, các nhóm chồng lấn một phần.
- Nhãn `Cluster 0/1` là tùy ý; không nên đặt tên nhóm chỉ dựa trên số thứ tự.
- Ward và GMM trong Step 12 dùng `scikit-learn` để đối chiếu; K-means chính là bản tự cài đặt.
