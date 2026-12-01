"""Khám phá dữ liệu (EDA): thiếu dữ liệu, phân phối, ngoại lệ, tương quan."""
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import load_config, resolve_path
from src.preprocess import load_data, detect_outliers, log_transform


def summary_tables(df, features):
    """Bảng thống kê: mô tả, độ lệch, ngoại lệ IQR trên thang gốc và thang log."""
    desc = df[features].describe().T
    desc["skew"] = df[features].skew()
    _, b_raw = detect_outliers(df, features)
    _, b_log = detect_outliers(log_transform(df, features), features)
    out = pd.DataFrame({"Outliers_raw": b_raw["Outlier_count"], "Outliers_log": b_log["Outlier_count"]})
    return desc, out


def run(config=None, run_dir=None):
    config = config or load_config()
    feats = list(config["features"])
    df = load_data(config)
    processed = resolve_path(config["processed_dir"]); processed.mkdir(parents=True, exist_ok=True)
    desc, outl = summary_tables(df, feats)
    desc.round(3).to_csv(processed / "eda_describe.csv")
    outl.to_csv(processed / "eda_outliers.csv")
    if run_dir is None:
        return desc, outl
    run_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 6, figsize=(22, 7))
    for i, c in enumerate(feats):
        sns.histplot(df[c], bins=30, kde=True, ax=axes[0, i], color="steelblue"); axes[0, i].set_title(c)
        sns.boxplot(y=df[c], ax=axes[1, i], color="lightsteelblue")
    plt.tight_layout(); fig.savefig(run_dir / "feature_distributions.png", dpi=130); plt.close(fig)

    logged = log_transform(df, feats)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    for ax, data, title in zip(axes, [df[feats], logged], ["Tương quan (thang gốc)", "Tương quan (sau ln)"]):
        sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax); ax.set_title(title)
    plt.tight_layout(); fig.savefig(run_dir / "correlation_heatmaps.png", dpi=130); plt.close(fig)

    ch = df["Channel"].map(config["channel_labels"])
    pairs = [("Milk", "Grocery"), ("Grocery", "Detergents_Paper"), ("Fresh", "Frozen")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (a, b) in zip(axes, pairs):
        sns.scatterplot(x=logged[a], y=logged[b], hue=ch, s=35, alpha=.7, ax=ax)
        ax.set_title(f"ln({a}) và ln({b}) theo Channel")
    plt.tight_layout(); fig.savefig(run_dir / "eda_scatterplots.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ch.value_counts().plot.bar(ax=axes[0], color="steelblue", rot=0); axes[0].set_title("Số khách hàng theo Channel")
    df["Region"].map(config["region_labels"]).value_counts().plot.bar(ax=axes[1], color="seagreen", rot=0)
    axes[1].set_title("Số khách hàng theo Region")
    plt.tight_layout(); fig.savefig(run_dir / "channel_region_counts.png", dpi=130); plt.close(fig)
    return desc, outl
