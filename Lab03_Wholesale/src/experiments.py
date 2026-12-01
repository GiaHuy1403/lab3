"""Thực nghiệm mở rộng: so sánh cách tiền xử lý, Grid Search, so sánh thuật toán, hội tụ."""
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.kmeans import KMeans
from src.preprocess import build_variants
from src.utils import (load_config, silhouette_score_sample, calinski_harabasz,
                       davies_bouldin, adjusted_rand_index)


def _scores(X, labels, channel, sample_size):
    labels = np.asarray(labels)
    sizes = np.bincount(labels - labels.min())
    sizes = sizes[sizes > 0]
    return {"Silhouette": silhouette_score_sample(X, labels, sample_size),
            "Calinski_Harabasz": calinski_harabasz(X, labels),
            "Davies_Bouldin": davies_bouldin(X, labels),
            "ARI_vs_Channel": adjusted_rand_index(channel, labels),
            "Min_cluster_size": int(sizes.min()), "Max_cluster_pct": float(100 * sizes.max() / len(labels))}


def run_variant_comparison(df, config=None):
    """So sánh Raw_Z, Log_Z, Log_Z_Clean (K-means++), K = 2..8."""
    config = config or load_config()
    variants = build_variants(df, config)
    rows = []
    for name in config["preprocessing_variants"]:
        v = variants[name]
        ch = df.loc[v["index"], "Channel"].to_numpy()
        for k in config["k_values"]:
            m = KMeans(k, init="k-means++", max_iter=config["max_iter"], tol=config["tolerance"],
                       random_state=config["random_state"]).fit(v["X"])
            rows.append({"Variant": name, "N": len(v["X"]), "K": k, "Inertia": m.inertia_,
                         **_scores(v["X"], m.labels_, ch, config["silhouette_sample_size"])})
    return pd.DataFrame(rows)


def run_grid_search(df, config=None, variant="Log_Z_Clean"):
    """Grid Search: K × init × max_iter trên một phiên bản dữ liệu."""
    config = config or load_config()
    v = build_variants(df, config)[variant]
    ch = df.loc[v["index"], "Channel"].to_numpy()
    rows = []
    for k in config["k_values"]:
        for init in config["initializations"]:
            for mi in config["max_iter_candidates"]:
                m = KMeans(k, init=init, max_iter=mi, tol=config["tolerance"],
                           random_state=config["random_state"]).fit(v["X"])
                rows.append({"K": k, "Init": init, "Max_Iter": mi, "N_iter": m.n_iter_,
                             "Converged": bool(m.converged_), "Inertia": m.inertia_,
                             **_scores(v["X"], m.labels_, ch, config["silhouette_sample_size"])})
    return pd.DataFrame(rows)


def run_algorithm_comparison(df, config=None, variant="Log_Z_Clean", ks=(2, 3, 4, 5, 6)):
    """K-means (tự cài đặt) vs Ward vs Gaussian Mixture (scikit-learn, chỉ để đối chiếu)."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.mixture import GaussianMixture
    config = config or load_config()
    v = build_variants(df, config)[variant]
    X, ch = v["X"], df.loc[v["index"], "Channel"].to_numpy()
    rows = []
    for k in ks:
        km = KMeans(k, init="k-means++", max_iter=config["max_iter"], tol=config["tolerance"],
                    random_state=config["random_state"]).fit(X)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        gmm = GaussianMixture(k, covariance_type="full", n_init=5, random_state=config["random_state"]).fit(X)
        for name, lab, extra in [("K-means", km.labels_, {}), ("Hierarchical (Ward)", ward, {}),
                                 ("GMM", gmm.predict(X), {"BIC": gmm.bic(X)})]:
            rows.append({"Algorithm": name, "K": k, **_scores(X, lab, ch, config["silhouette_sample_size"]), **extra})
    return pd.DataFrame(rows)


def pca_variance(X):
    Xc = X - X.mean(axis=0)
    S = np.linalg.svd(Xc, compute_uv=False)
    ratio = S ** 2 / np.sum(S ** 2)
    return pd.DataFrame({"PC": [f"PC{i+1}" for i in range(len(ratio))], "Explained_ratio": ratio,
                         "Cumulative": ratio.cumsum()})


def plot_comparison(results, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for name, g in results.groupby("Variant"):
        axes[0].plot(g.K, g.Silhouette, "o-", label=name)
        axes[1].plot(g.K, g.Davies_Bouldin, "o-", label=name)
        axes[2].plot(g.K, g.ARI_vs_Channel, "o-", label=name)
    for ax, t in zip(axes, ["Silhouette (cao hơn tốt hơn)", "Davies-Bouldin (thấp hơn tốt hơn)", "ARI so với Channel"]):
        ax.set_title(t); ax.set_xlabel("K"); ax.grid(alpha=.3)
    axes[0].legend()
    plt.tight_layout(); fig.savefig(run_dir / "variant_comparison.png", dpi=130); plt.close(fig)


def plot_convergence(model, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    h = pd.DataFrame(model.history_)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(h["iteration"], h["inertia"], "o-"); axes[0].set(title="Inertia theo vòng lặp", xlabel="Iteration", ylabel="Inertia")
    axes[1].plot(h["iteration"], h["centroid_shift"], "o-r"); axes[1].set(title="Độ dịch chuyển tâm cụm", xlabel="Iteration", ylabel="Centroid shift")
    for a in axes: a.grid(alpha=.3)
    plt.tight_layout(); fig.savefig(run_dir / "kmeans_convergence.png", dpi=130); plt.close(fig)
    return h
