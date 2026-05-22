"""Cached data and model loading for Streamlit app."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    AREA_FEATURES_FILE,
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    REPORTS_DIR,
)
from src.preprocessing.data_cleaner import clean_restaurant_data, load_raw_data
from src.features.feature_engineering import build_area_features, build_restaurant_ml_features
from src.clustering.area_clustering import predict_area_clusters
from src.clustering.competition_dbscan import aggregate_competition_by_area
from src.recommendation.recommendation_engine import LocationRecommendationEngine


@st.cache_data(show_spinner="Loading restaurant data...")
def load_restaurants() -> pd.DataFrame:
    """Load cleaned restaurant data."""
    if PROCESSED_DATA_FILE.exists():
        return pd.read_csv(PROCESSED_DATA_FILE)
    raw = load_raw_data(RAW_DATA_FILE)
    return clean_restaurant_data(raw)


@st.cache_data(show_spinner="Building area intelligence...")
def load_area_intelligence(_restaurants: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load or build area features, clusters, and competition data."""
    if AREA_FEATURES_FILE.exists():
        area_features = pd.read_csv(AREA_FEATURES_FILE)
    else:
        area_features = build_area_features(_restaurants)

    clustered_path = REPORTS_DIR / "clustered_areas.csv"
    competition_path = REPORTS_DIR / "area_competition.csv"

    if clustered_path.exists():
        clustered = pd.read_csv(clustered_path)
    else:
        try:
            clustered = predict_area_clusters(area_features)
        except Exception:
            clustered = area_features.copy()
            clustered["cluster_label"] = "Unclustered"

    if competition_path.exists():
        competition = pd.read_csv(competition_path)
    else:
        competition = pd.DataFrame()

    return area_features, clustered, competition


@st.cache_resource
def get_recommendation_engine(
    restaurants: pd.DataFrame,
    area_features: pd.DataFrame,
    clustered: pd.DataFrame,
    competition: pd.DataFrame,
) -> LocationRecommendationEngine:
    """Initialize recommendation engine."""
    comp = competition if not competition.empty else None
    return LocationRecommendationEngine(
        restaurants=restaurants,
        area_features=area_features,
        clustered_areas=clustered,
        area_competition=comp,
    )
