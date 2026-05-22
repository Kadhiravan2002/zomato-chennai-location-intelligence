"""
AI-Based Restaurant Location Intelligence System
Main training pipeline — run: python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AREA_FEATURES_FILE, PROCESSED_DATA_FILE
from src.preprocessing.data_cleaner import run_cleaning_pipeline
from src.features.feature_engineering import build_area_features, build_restaurant_ml_features
from src.clustering.area_clustering import fit_area_clusters, get_cluster_summary
from src.clustering.competition_dbscan import fit_competition_dbscan, aggregate_competition_by_area
from src.modeling.rating_predictor import train_rating_model
from src.utils.helpers import ensure_dir, save_json
from src.config import FIGURES_DIR, REPORTS_DIR


def run_training_pipeline() -> dict:
    """Execute full ML training and feature engineering pipeline."""
    print("=" * 60)
    print("Restaurant Location Intelligence — Training Pipeline")
    print("=" * 60)

    # 1. Data Cleaning
    print("\n[1/6] Data Cleaning...")
    restaurants = run_cleaning_pipeline()
    print(f"  Cleaned records: {len(restaurants):,}")

    # 2. Feature Engineering
    print("\n[2/6] Feature Engineering...")
    area_features = build_area_features(restaurants)
    area_features.to_csv(AREA_FEATURES_FILE, index=False)
    print(f"  Areas analyzed: {len(area_features):,}")

    ml_df = build_restaurant_ml_features(restaurants, area_features)
    ml_df = ml_df.merge(
        area_features[["area", "market_maturity"]],
        on="area",
        how="left",
    )

    # 3. KMeans Clustering
    print("\n[3/6] KMeans Area Segmentation...")
    _, _, clustered_areas = fit_area_clusters(area_features)
    cluster_summary = get_cluster_summary(clustered_areas)
    print(cluster_summary.to_string(index=False))

    # 4. DBSCAN Competition Analysis
    print("\n[4/6] DBSCAN Competition Density...")
    _, dbscan_df = fit_competition_dbscan(restaurants)
    area_competition = aggregate_competition_by_area(dbscan_df)
    clustered_areas = clustered_areas.merge(area_competition, on="area", how="left")

    # 5. CatBoost Rating Model
    print("\n[5/6] Training CatBoost Rating Predictor...")
    model, metrics = train_rating_model(ml_df)
    print(f"  MAE:  {metrics['mae']}")
    print(f"  RMSE: {metrics['rmse']}")
    print(f"  R²:   {metrics['r2']}")

    # 6. Save reports
    print("\n[6/6] Saving outputs...")
    ensure_dir(REPORTS_DIR)
    clustered_areas.to_csv(REPORTS_DIR / "clustered_areas.csv", index=False)
    area_competition.to_csv(REPORTS_DIR / "area_competition.csv", index=False)

    save_json(
        {
            "total_restaurants": len(restaurants),
            "total_areas": len(area_features),
            "model_metrics": metrics,
            "top_areas": area_features.head(10)["area"].tolist(),
        },
        REPORTS_DIR / "training_summary.json",
    )

    print("\n" + "=" * 60)
    print("Training complete! Launch dashboard:")
    print("  streamlit run app/streamlit_app.py")
    print("=" * 60)

    return {
        "restaurants": restaurants,
        "area_features": area_features,
        "clustered_areas": clustered_areas,
        "area_competition": area_competition,
        "metrics": metrics,
    }


if __name__ == "__main__":
    run_training_pipeline()
