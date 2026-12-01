"""Huấn luyện K-means tự cài đặt cho nhiều K và chọn K theo Silhouette."""
import pickle

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.kmeans import KMeans
from src.utils import (load_config, resolve_path, silhouette_score_sample,
                       calinski_harabasz, davies_bouldin)


def metrics_row(X, model, sample_size):
    labels = np.asarray(model.labels_)
    sizes = np.bincount(labels, minlength=model.n_clusters)
    return {"K": model.n_clusters, "Inertia": float(model.inertia_), "N_iter": int(model.n_iter_),
            "Silhouette": silhouette_score_sample(X, labels, sample_size),
            "Calinski_Harabasz": calinski_harabasz(X, labels),
            "Davies_Bouldin": davies_bouldin(X, labels),
            "Min_cluster_size": int(sizes.min()), "Max_cluster_pct": float(100 * sizes.max() / len(X))}


def run(X, config=None, run_dir=None):
    config = config or load_config()
    models, rows = {}, []
    for k in config["k_values"]:
        m = KMeans(n_clusters=k, init=config["init"], max_iter=config["max_iter"],
                   tol=config["tolerance"], random_state=config["random_state"]).fit(X)
        models[k] = m
        rows.append(metrics_row(X, m, config["silhouette_sample_size"]))
    results = pd.DataFrame(rows)
    best_k = int(results.loc[results["Silhouette"].idxmax(), "K"])

    model_dir = resolve_path(config["model_dir"]); model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / "best_kmeans.pkl").open("wb") as f:
        pickle.dump(models[best_k], f)
    results.to_csv(resolve_path(config["processed_dir"]) / "k_selection_results.csv", index=False)

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
        axes[0].plot(results.K, results.Inertia, "o-"); axes[0].set_title("Elbow Method (Inertia)")
        axes[1].plot(results.K, results.Silhouette, "o-g"); axes[1].set_title("Silhouette theo K")
        axes[1].axvline(best_k, ls="--", c="gray")
        axes[2].plot(results.K, results.Davies_Bouldin, "o-r"); axes[2].set_title("Davies-Bouldin (thấp hơn tốt hơn)")
        for ax in axes: ax.set_xlabel("Số cụm K"); ax.grid(alpha=.3)
        plt.tight_layout(); fig.savefig(run_dir / "k_selection.png", dpi=130); plt.close(fig)
    return models, results, best_k
