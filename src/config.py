"""Project configuration and path constants."""

from pathlib import Path

# Root paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
MAPS_DIR = OUTPUTS_DIR / "maps"

# Data files
RAW_DATA_FILE = DATA_DIR / "Zomato_Chennai_Final.csv"
PROCESSED_DATA_FILE = DATA_DIR / "processed_restaurants.csv"
AREA_FEATURES_FILE = DATA_DIR / "area_features.csv"

# Model artifacts
RATING_MODEL_PATH = MODELS_DIR / "catboost_rating_model.cbm"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_area_model.pkl"
DBSCAN_MODEL_PATH = MODELS_DIR / "dbscan_competition_model.pkl"
FEATURE_PIPELINE_PATH = MODELS_DIR / "feature_pipeline.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Column mappings
COL_RENAME = {
    "name_of_restaurant": "restaurant_name",
    "features/category": "features",
    "area/location": "area",
    "market_segment": "category",
}

# Business constants
PREMIUM_RATING_THRESHOLD = 4.2
HIGH_DEMAND_PERCENTILE = 0.75
LOW_COMPETITION_PERCENTILE = 0.25
CHENNAI_CENTER = (13.0827, 80.2707)

# ML hyperparameters
RANDOM_STATE = 42
KMEANS_N_CLUSTERS = 6
DBSCAN_EPS = 0.008
DBSCAN_MIN_SAMPLES = 5

# Streamlit
APP_TITLE = "AI-Based Restaurant Location Intelligence System"
APP_SUBTITLE = "Chennai Market Analytics & Location Recommendations"
