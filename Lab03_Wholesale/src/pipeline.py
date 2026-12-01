"""Điều phối toàn bộ quy trình: EDA → tiền xử lý → huấn luyện → đánh giá → thực nghiệm mở rộng."""
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import eda, preprocess, train, evaluate, experiments
from src.preprocess import load_data, clean_data
from src.utils import load_config, resolve_path

KEY_IMAGES = {
    "01_eda/feature_distributions.png": "feature_distributions.png",
    "01_eda/correlation_heatmaps.png": "correlation_heatmaps.png",
    "01_eda/eda_scatterplots.png": "eda_scatterplots.png",
    "02_preprocessing/before_after_log.png": "before_after_log.png",
    "03_training/k_selection.png": "k_selection.png",
    "04_evaluation/clusters_pca.png": "clusters_pca.png",
    "04_evaluation/cluster_profile.png": "cluster_profile.png",
    "04_evaluation/clusters_scatter.png": "clusters_scatter.png",
    "05_extended/variant_comparison.png": "variant_comparison.png",
    "05_extended/kmeans_convergence.png": "kmeans_convergence.png",
}


def describe_cluster(zrow, threshold=0.5):
    """Mô tả ngắn một cụm dựa trên z-score trung bình (không gian ln)."""
    high = [f for f, z in zrow.items() if z >= threshold]
    low = [f for f, z in zrow.items() if z <= -threshold]
    parts = []
    if high: parts.append("chi tiêu cao: " + ", ".join(high))
    if low: parts.append("chi tiêu thấp: " + ", ".join(low))
    return "; ".join(parts) if parts else "gần mức trung bình ở mọi nhóm hàng"


def main(run_id=None):
    t0 = time.time()
    config = load_config()
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    base = resolve_path(config["figure_dir"]) / "wholesale_customers" / run_id
    d = {k: base / k for k in ["01_eda", "02_preprocessing", "03_training", "04_evaluation", "05_extended"]}

    print(f"[{run_id}] 1/5 EDA"); eda.run(config, d["01_eda"])
    print(f"[{run_id}] 2/5 Tiền xử lý")
    df_clean, X, means, stds, pre = preprocess.run(config, d["02_preprocessing"])
    print(f"[{run_id}] 3/5 Huấn luyện K-means")
    models, results, best_k = train.run(X, config, d["03_training"])
    print(f"[{run_id}] 4/5 Đánh giá cụm (K={best_k})")
    dfc, prof, share, ch, rg, ari, zmean = evaluate.run(df_clean, X, models[best_k], config, d["04_evaluation"])

    print(f"[{run_id}] 5/5 Thực nghiệm mở rộng")
    df_all = clean_data(load_data(config), config)
    variants = experiments.run_variant_comparison(df_all, config)
    grid = experiments.run_grid_search(df_all, config)
    algos = experiments.run_algorithm_comparison(df_all, config)
    pcav = experiments.pca_variance(X)
    experiments.plot_comparison(variants, d["05_extended"])
    experiments.plot_convergence(models[best_k], d["05_extended"])

    proc = resolve_path(config["processed_dir"])
    dfc.to_csv(proc / "customer_clusters.csv", index=False)
    prof.round(2).to_csv(proc / "cluster_profile.csv")
    share.round(2).to_csv(proc / "cluster_spend_share.csv")
    variants.round(4).to_csv(proc / "variant_comparison.csv", index=False)
    grid.round(4).to_csv(proc / "grid_search_results.csv", index=False)
    algos.round(4).to_csv(proc / "algorithm_comparison.csv", index=False)
    pcav.round(4).to_csv(proc / "pca_variance.csv", index=False)

    img_dir = resolve_path(config["image_dir"]); img_dir.mkdir(parents=True, exist_ok=True)
    for src_rel, name in KEY_IMAGES.items():
        if (base / src_rel).exists():
            shutil.copy(base / src_rel, img_dir / name)

    best = results.loc[results.K == best_k].iloc[0]
    metrics = pd.DataFrame([{"Run_ID": run_id, "Status": "SUCCESS", "Customer_Count": len(df_clean),
                             "Selected_K": best_k, "Inertia": best.Inertia, "Silhouette": best.Silhouette,
                             "Davies_Bouldin": best.Davies_Bouldin, "ARI_vs_Channel": ari,
                             "Runtime_sec": round(time.time() - t0, 1)}])
    rep = resolve_path("reports"); rep.mkdir(exist_ok=True)
    mpath = rep / "metrics_summary.csv"
    metrics.to_csv(mpath, mode="a", header=not mpath.exists(), index=False)

    lines = [f"# Kết quả Run `{run_id}`", "",
             f"- Số khách hàng gốc: **{pre['rows_raw']}**; loại ngoại lệ (≥ {config['outlier_min_features']} đặc trưng): **{pre['outliers_removed']}**; dùng để phân cụm: **{pre['rows_for_clustering']}**.",
             f"- K được chọn theo Silhouette: **{best_k}** (Silhouette = {best.Silhouette:.4f}, Davies-Bouldin = {best.Davies_Bouldin:.4f}, Inertia = {best.Inertia:.2f}).",
             f"- ARI giữa cụm và `Channel`: **{ari:.3f}**.", "", "## Hồ sơ cụm (z-score trung bình trong không gian ln)", ""]
    for c in zmean.index:
        lines.append(f"- **Cluster {c}** ({int(prof.loc[c, 'Count'])} khách, {prof.loc[c, 'Percent']:.1f}%): {describe_cluster(zmean.loc[c])}")
    lines += ["", "## Bảng chọn K", "", results.round(4).to_markdown(index=False) if hasattr(results, "to_markdown") else results.round(4).to_string(index=False)]
    (resolve_path("docs") / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[{run_id}] Hoàn tất sau {time.time()-t0:.1f}s. K={best_k}, Silhouette={best.Silhouette:.4f}")
    return run_id


if __name__ == "__main__":
    main()
