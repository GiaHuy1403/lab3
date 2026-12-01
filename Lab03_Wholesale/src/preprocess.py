"""Tiền xử lý: làm sạch, log, phát hiện ngoại lệ (Tukey) và chuẩn hóa Z-score."""
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import load_config, resolve_path


def load_data(config=None):
    """Đọc CSV gốc và kiểm tra các cột bắt buộc."""
    config = config or load_config()
    df = pd.read_csv(resolve_path(config["data_path"]))
    # Tên gốc của UCI là 'Delicassen'; thống nhất thành 'Delicatessen'.
    df = df.rename(columns={"Delicassen": "Delicatessen"})
    required = list(config["features"]) + list(config["descriptor_columns"])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {missing}")
    return df


def clean_data(df, config=None):
    """Loại dòng trùng, ép kiểu số, loại dòng thiếu/vô hạn/không dương (vì dùng log)."""
    config = config or load_config()
    feats = list(config["features"])
    out = df.drop_duplicates().copy()
    for c in feats:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=feats)
    finite = np.isfinite(out[feats].to_numpy(float)).all(axis=1)
    out = out.loc[finite]
    if config.get("log_transform", True):
        out = out.loc[(out[feats] > 0).all(axis=1)]
    return out.reset_index(drop=True)


def log_transform(df, features):
    """ln(x) cho các đặc trưng chi tiêu (đã đảm bảo x > 0)."""
    return np.log(df[features].astype(float))


def detect_outliers(data, features, iqr_factor=1.5):
    """Trả về (bảng cờ ngoại lệ theo đặc trưng, bảng ngưỡng) theo quy tắc Tukey."""
    q1, q3 = data[features].quantile(0.25), data[features].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
    flags = (data[features] < lower) | (data[features] > upper)
    bounds = pd.DataFrame({"Q1": q1, "Q3": q3, "IQR": iqr, "Lower": lower, "Upper": upper,
                           "Outlier_count": flags.sum(axis=0)})
    return flags, bounds


def standardize(data, features):
    """Z-score (ddof=0). Trả về (ma trận X, means, stds)."""
    means = data[features].mean()
    stds = data[features].std(ddof=0).replace(0, 1)
    X = ((data[features] - means) / stds).to_numpy(float)
    return X, means, stds


def build_variants(df, config=None):
    """Tạo 3 phiên bản dữ liệu để so sánh: Raw_Z, Log_Z, Log_Z_Clean.

    Trả về dict: tên -> {X, index, means, stds, space}.
    """
    config = config or load_config()
    feats = list(config["features"])
    logged = log_transform(df, feats)
    flags, _ = detect_outliers(logged, feats, config["iqr_factor"])
    keep = flags.sum(axis=1).to_numpy() < config["outlier_min_features"]

    variants = {}
    Xr, mr, sr = standardize(df, feats)
    variants["Raw_Z"] = dict(X=Xr, index=df.index.to_numpy(), means=mr, stds=sr, space="raw")
    Xl, ml, sl = standardize(logged, feats)
    variants["Log_Z"] = dict(X=Xl, index=df.index.to_numpy(), means=ml, stds=sl, space="log")
    Xc, mc, sc = standardize(logged.loc[keep], feats)
    variants["Log_Z_Clean"] = dict(X=Xc, index=df.index[keep].to_numpy(), means=mc, stds=sc, space="log")
    return variants


def run(config=None, run_dir=None):
    """Chạy toàn bộ tiền xử lý, lưu CSV/JSON vào data/processed và hình vào run_dir."""
    config = config or load_config()
    feats = list(config["features"])
    processed = resolve_path(config["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)

    df_raw = load_data(config)
    df = clean_data(df_raw, config)
    logged = log_transform(df, feats)
    flags, bounds = detect_outliers(logged, feats, config["iqr_factor"])
    n_out = flags.sum(axis=1)
    is_out = n_out >= config["outlier_min_features"]

    df_clean = df.loc[~is_out].reset_index(drop=True)
    outliers = df.loc[is_out].copy()
    outliers["Outlier_features"] = n_out[is_out]
    logged_clean = log_transform(df_clean, feats)
    X, means, stds = standardize(logged_clean, feats)

    df_clean.to_csv(processed / "customers_clean.csv", index=False)
    outliers.to_csv(processed / "outliers_removed.csv")
    bounds.round(4).to_csv(processed / "outlier_bounds_log.csv")
    np.save(processed / "X_scaled.npy", X)
    scaler = {"features": feats, "log_transform": bool(config["log_transform"]),
              "means": means.to_dict(), "stds": stds.to_dict()}
    (processed / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")

    summary = {"rows_raw": int(len(df_raw)), "rows_after_cleaning": int(len(df)),
               "outliers_removed": int(is_out.sum()), "rows_for_clustering": int(len(df_clean))}
    (processed / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 6, figsize=(22, 6))
        for i, c in enumerate(feats):
            axes[0, i].hist(df[c], bins=30, color="indianred"); axes[0, i].set_title(f"{c}\n(gốc, skew={df[c].skew():.1f})", fontsize=9)
            axes[1, i].hist(logged[c], bins=30, color="steelblue"); axes[1, i].set_title(f"ln({c})\n(skew={logged[c].skew():.1f})", fontsize=9)
        plt.tight_layout(); fig.savefig(run_dir / "before_after_log.png", dpi=130); plt.close(fig)
    return df_clean, X, means, stds, summary
