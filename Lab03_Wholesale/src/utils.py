"""Các hàm tiện ích dùng chung: cấu hình, đường dẫn và chỉ số đánh giá bằng NumPy."""
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config():
    """Đọc cấu hình từ config.yaml."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy config: {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("config.yaml không hợp lệ.")
    return config


def resolve_path(path):
    """Chuyển đường dẫn tương đối (so với thư mục gốc dự án) thành tuyệt đối."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def silhouette_score_sample(X, labels, sample_size=1000, random_state=42):
    """Silhouette trên mẫu bằng ma trận khoảng cách Euclid (vector hóa theo cụm).

    Bộ dữ liệu có 440 khách hàng nên mặc định tính trên toàn bộ dữ liệu.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if len(X) != len(labels):
        raise ValueError("X và labels phải có cùng số phần tử.")
    rng = np.random.default_rng(random_state)
    if len(X) > sample_size:
        idx = rng.choice(len(X), size=sample_size, replace=False)
        X, labels = X[idx], labels[idx]

    groups = np.unique(labels)
    n = len(X)
    if len(groups) < 2 or len(groups) >= n:
        return float("nan")

    squared = np.sum(X * X, axis=1)
    distances = np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * X @ X.T, 0.0))
    mean_distances = np.empty((n, len(groups)), dtype=float)
    own_counts, own_masks = np.empty(len(groups), dtype=int), []
    for j, group in enumerate(groups):
        mask = labels == group
        own_counts[j] = int(mask.sum())
        own_masks.append(mask)
        mean_distances[:, j] = distances[:, mask].mean(axis=1)

    scores = np.zeros(n, dtype=float)
    for j, mask in enumerate(own_masks):
        if own_counts[j] <= 1:
            continue
        a = distances[np.ix_(mask, mask)].sum(axis=1) / (own_counts[j] - 1)
        other = mean_distances[mask].copy()
        other[:, j] = np.inf
        b = other.min(axis=1)
        denom = np.maximum(a, b)
        scores[mask] = np.divide(b - a, denom, out=np.zeros_like(a), where=denom > 0)
    return float(scores.mean())


def calinski_harabasz(X, labels, centers=None):
    """Calinski-Harabasz = (SSB/(k-1)) / (SSW/(n-k)); cao hơn là tốt hơn."""
    X, labels = np.asarray(X, float), np.asarray(labels)
    groups = np.unique(labels)
    n, k = len(X), len(groups)
    if k < 2 or k >= n:
        return float("nan")
    overall = X.mean(axis=0)
    ssb = ssw = 0.0
    for g in groups:
        pts = X[labels == g]
        c = pts.mean(axis=0)
        ssb += len(pts) * np.sum((c - overall) ** 2)
        ssw += np.sum((pts - c) ** 2)
    return float((ssb / (k - 1)) / (ssw / (n - k))) if ssw > 0 else float("nan")


def davies_bouldin(X, labels):
    """Davies-Bouldin; thấp hơn là tốt hơn."""
    X, labels = np.asarray(X, float), np.asarray(labels)
    groups = np.unique(labels)
    k = len(groups)
    if k < 2:
        return float("nan")
    cents = np.array([X[labels == g].mean(axis=0) for g in groups])
    scat = np.array([np.mean(np.linalg.norm(X[labels == g] - cents[i], axis=1))
                     for i, g in enumerate(groups)])
    sep = np.linalg.norm(cents[:, None, :] - cents[None, :, :], axis=2)
    np.fill_diagonal(sep, np.inf)
    return float(np.mean(np.max((scat[:, None] + scat[None, :]) / sep, axis=1)))


def adjusted_rand_index(a, b):
    """Adjusted Rand Index giữa hai cách gán nhãn (đối chiếu cụm với Channel)."""
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    comb2 = lambda x: x * (x - 1) / 2.0
    sum_cells = comb2(table).sum()
    sum_rows, sum_cols = comb2(table.sum(1)).sum(), comb2(table.sum(0)).sum()
    total = comb2(len(a))
    expected = sum_rows * sum_cols / total if total else 0.0
    max_index = 0.5 * (sum_rows + sum_cols)
    return float((sum_cells - expected) / (max_index - expected)) if max_index != expected else 1.0
