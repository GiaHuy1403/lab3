"""Dự đoán cụm cho khách hàng mới bằng model và scaler đã lưu."""
import json
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from src.utils import load_config, resolve_path


def load_artifacts(config=None):
    config = config or load_config()
    with (resolve_path(config["model_dir"]) / "best_kmeans.pkl").open("rb") as f:
        model = pickle.load(f)
    scaler = json.loads((resolve_path(config["processed_dir"]) / "scaler.json").read_text(encoding="utf-8"))
    return model, scaler


def predict_customer(spending, model=None, scaler=None, config=None):
    """spending: dict {Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicatessen} theo đơn vị gốc (> 0)."""
    if model is None or scaler is None:
        model, scaler = load_artifacts(config)
    feats = scaler["features"]
    missing = [f for f in feats if f not in spending]
    if missing:
        raise ValueError(f"Thiếu đặc trưng: {missing}")
    x = np.array([float(spending[f]) for f in feats])
    if not np.isfinite(x).all() or (scaler["log_transform"] and (x <= 0).any()):
        raise ValueError("Chi tiêu phải là số hữu hạn và > 0 (vì dùng ln).")
    if scaler["log_transform"]:
        x = np.log(x)
    mu = np.array([scaler["means"][f] for f in feats]); sd = np.array([scaler["stds"][f] for f in feats])
    z = ((x - mu) / sd)[None, :]
    cluster = int(model.predict(z)[0])
    dist = np.linalg.norm(model.centers_ - z, axis=1)
    return {"cluster": cluster, "distances": dist.round(3).tolist()}


def save_inference_history(spending, result, config=None):
    config = config or load_config()
    path = resolve_path("reports") / "inference_history.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"Timestamp": datetime.now().isoformat(timespec="seconds"), **spending, "Cluster": result["cluster"]}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
