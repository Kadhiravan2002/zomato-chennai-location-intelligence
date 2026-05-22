"""DBSCAN-based competition density analysis on geospatial coordinates."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from src.config import DBSCAN_EPS, DBSCAN_MIN_SAMPLES, DBSCAN_MODEL_PATH, RANDOM_STATE


def fit_competition_dbscan(
    df: pd.DataFrame,
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
    save_path: Path | None = DBSCAN_MODEL_PATH,
) -> tuple[DBSCAN, pd.DataFrame]:
    """
    Apply DBSCAN on lat/lon to identify competition hotspots.

    Noise points (-1) indicate lower density zones (potential opportunity).
    """
    coords = df[["latitude", "longitude"]].values
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(coords)

    result = df.copy()
    result["dbscan_cluster"] = labels
    result["is_competition_hotspot"] = (labels >= 0).astype(int)
    result["is_low_competition_zone"] = (labels == -1).astype(int)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "model": dbscan,
            "eps": eps,
            "min_samples": min_samples,
        }
        with open(save_path, "wb") as f:
            pickle.dump(artifact, f)

    return dbscan, result


def aggregate_competition_by_area(dbscan_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize DBSCAN competition metrics per area."""
    return (
        dbscan_df.groupby("area")
        .agg(
            hotspot_ratio=("is_competition_hotspot", "mean"),
            low_competition_ratio=("is_low_competition_zone", "mean"),
            unique_dbscan_clusters=("dbscan_cluster", lambda x: len(set(x) - {-1})),
        )
        .reset_index()
    )


def get_low_competition_areas(
    area_competition: pd.DataFrame, percentile: float = 0.75
) -> pd.DataFrame:
    """Return areas with highest low-competition ratio."""
    threshold = area_competition["low_competition_ratio"].quantile(percentile)
    return area_competition[
        area_competition["low_competition_ratio"] >= threshold
    ].sort_values("low_competition_ratio", ascending=False)
