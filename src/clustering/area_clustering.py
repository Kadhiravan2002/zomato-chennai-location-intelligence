"""KMeans clustering for area market segmentation."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import KMEANS_MODEL_PATH, KMEANS_N_CLUSTERS, RANDOM_STATE


CLUSTER_FEATURES = [
    "restaurant_count",
    "avg_area_rating",
    "competition_density",
    "premium_restaurant_ratio",
    "cuisine_diversity",
    "demand_score",
    "opportunity_score",
]


CLUSTER_LABELS = {
    0: "High Growth Opportunity",
    1: "Premium Dining Hub",
    2: "Competitive Food Street",
    3: "Emerging Neighborhood",
    4: "Stable Residential Market",
    5: "Underserved Niche Zone",
}


def fit_area_clusters(
    area_features: pd.DataFrame,
    n_clusters: int = KMEANS_N_CLUSTERS,
    save_path: Path | None = KMEANS_MODEL_PATH,
) -> tuple[KMeans, StandardScaler, pd.DataFrame]:
    """Fit KMeans on area-level features and assign cluster labels."""
    X = area_features[CLUSTER_FEATURES].fillna(0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    result = area_features.copy()
    result["cluster_id"] = labels
    result["cluster_label"] = result["cluster_id"].map(
        lambda x: CLUSTER_LABELS.get(x, f"Cluster {x}")
    )

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {"model": kmeans, "scaler": scaler, "features": CLUSTER_FEATURES}
        with open(save_path, "wb") as f:
            pickle.dump(artifact, f)

    return kmeans, scaler, result


def predict_area_clusters(
    area_features: pd.DataFrame,
    model_path: Path = KMEANS_MODEL_PATH,
) -> pd.DataFrame:
    """Assign cluster labels using saved KMeans model."""
    with open(model_path, "rb") as f:
        artifact = pickle.load(f)

    kmeans = artifact["model"]
    scaler = artifact["scaler"]
    features = artifact["features"]

    X = area_features[features].fillna(0).values
    labels = kmeans.predict(scaler.transform(X))

    result = area_features.copy()
    result["cluster_id"] = labels
    result["cluster_label"] = result["cluster_id"].map(
        lambda x: CLUSTER_LABELS.get(x, f"Cluster {x}")
    )
    return result


def get_cluster_summary(clustered_areas: pd.DataFrame) -> pd.DataFrame:
    """Summarize cluster characteristics."""
    return (
        clustered_areas.groupby(["cluster_id", "cluster_label"])
        .agg(
            area_count=("area", "count"),
            avg_rating=("avg_area_rating", "mean"),
            avg_restaurants=("restaurant_count", "mean"),
            avg_success=("area_success_score", "mean"),
        )
        .reset_index()
        .sort_values("avg_success", ascending=False)
    )
