"""Đánh giá cụm: hồ sơ cụm theo đơn vị gốc, đối chiếu Channel/Region, trực quan hóa PCA."""
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import load_config, adjusted_rand_index


def pca_2d(X):
    """PCA bằng SVD (NumPy). Trả về (điểm chiếu, tỉ lệ phương sai giải thích, thành phần chính)."""
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ratio = S ** 2 / np.sum(S ** 2)
    return Xc @ Vt.T, ratio, Vt


def cluster_profile(df_clustered, features):
    """Số lượng, trung bình, trung vị chi tiêu (đơn vị gốc) theo cụm."""
    g = df_clustered.groupby("Cluster")[features]
    prof = pd.concat({"mean": g.mean(), "median": g.median()}, axis=1)
    prof.columns = [f"{f}_{s}" for s, f in prof.columns]
    prof.insert(0, "Count", df_clustered["Cluster"].value_counts().sort_index())
    prof.insert(1, "Percent", 100 * prof["Count"] / len(df_clustered))
    return prof


def spend_share(df_clustered, features):
    """Cơ cấu chi tiêu (%) của từng cụm theo nhóm hàng."""
    tot = df_clustered.groupby("Cluster")[features].sum()
    return tot.div(tot.sum(axis=1), axis=0) * 100


def descriptor_crosstabs(df_clustered, config):
    ch = pd.crosstab(df_clustered["Cluster"], df_clustered["Channel"].map(config["channel_labels"]), normalize="index") * 100
    rg = pd.crosstab(df_clustered["Cluster"], df_clustered["Region"].map(config["region_labels"]), normalize="index") * 100
    ari = adjusted_rand_index(df_clustered["Channel"], df_clustered["Cluster"])
    return ch, rg, ari


def run(df_clean, X, model, config=None, run_dir=None):
    config = config or load_config()
    feats = list(config["features"])
    dfc = df_clean.copy()
    dfc["Cluster"] = model.predict(X)
    prof = cluster_profile(dfc, feats)
    share = spend_share(dfc, feats)
    ch, rg, ari = descriptor_crosstabs(dfc, config)
    zmean = pd.DataFrame(X, columns=feats).groupby(dfc["Cluster"].to_numpy()).mean()

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")
        P, ratio, _ = pca_2d(X)
        centers_p = (model.centers_ - X.mean(axis=0)) @ pca_2d(X)[2].T
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, hue, title in zip(axes, [dfc["Cluster"], dfc["Channel"].map(config["channel_labels"])],
                                  ["Cụm K-means", "Channel thực tế (đối chiếu)"]):
            sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=hue, palette="tab10", s=40, alpha=.75, ax=ax)
            ax.set_title(f"PCA 2D — {title}"); ax.set_xlabel(f"PC1 ({ratio[0]:.1%})"); ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")
        axes[0].scatter(centers_p[:, 0], centers_p[:, 1], c="black", marker="X", s=220, edgecolors="white", label="Centroid")
        axes[0].legend(title="Cluster")
        plt.tight_layout(); fig.savefig(run_dir / "clusters_pca.png", dpi=130); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        sns.heatmap(zmean, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0]); axes[0].set_title("Z-score trung bình (không gian ln) theo cụm")
        share.plot.bar(stacked=True, ax=axes[1], rot=0, colormap="tab20"); axes[1].set_title("Cơ cấu chi tiêu (%) theo cụm"); axes[1].set_ylabel("%")
        plt.tight_layout(); fig.savefig(run_dir / "cluster_profile.png", dpi=130); plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for ax, (a, b) in zip(axes, [("Milk", "Grocery"), ("Grocery", "Detergents_Paper"), ("Fresh", "Frozen")]):
            sns.scatterplot(x=np.log(dfc[a]), y=np.log(dfc[b]), hue=dfc["Cluster"], palette="tab10", s=40, alpha=.75, ax=ax)
            ax.set_xlabel(f"ln({a})"); ax.set_ylabel(f"ln({b})"); ax.set_title(f"{a} và {b}")
        plt.tight_layout(); fig.savefig(run_dir / "clusters_scatter.png", dpi=130); plt.close(fig)
    return dfc, prof, share, ch, rg, ari, zmean
