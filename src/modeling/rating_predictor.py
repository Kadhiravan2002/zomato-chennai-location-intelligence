"""CatBoost rating prediction model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import METADATA_PATH, RATING_MODEL_PATH, RANDOM_STATE


CATEGORICAL_FEATURES = ["area", "primary_cuisine", "category", "market_maturity"]
NUMERIC_FEATURES = [
    "feature_count",
    "has_delivery",
    "has_parking",
    "restaurant_count_per_area",
    "avg_area_rating",
    "competition_density",
    "premium_restaurant_ratio",
    "cuisine_diversity",
    "demand_score",
    "area_success_score",
    "cuisine_popularity_score",
    "cuisine_popularity_score_row",
]

TARGET = "dining_rating"


def prepare_training_data(ml_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Prepare feature matrix and target for CatBoost."""
    available_cat = [c for c in CATEGORICAL_FEATURES if c in ml_df.columns]
    available_num = [c for c in NUMERIC_FEATURES if c in ml_df.columns]
    feature_cols = available_cat + available_num

    data = ml_df.dropna(subset=[TARGET]).copy()
    for col in available_cat:
        data[col] = data[col].astype(str).fillna("Unknown")

    X = data[feature_cols]
    y = data[TARGET]
    return X, y, available_cat


def train_rating_model(
    ml_df: pd.DataFrame,
    save_path: Path = RATING_MODEL_PATH,
    test_size: float = 0.2,
) -> tuple[CatBoostRegressor, dict]:
    """Train CatBoost regressor for dining rating prediction."""
    X, y, cat_features = prepare_training_data(ml_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )

    model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.08,
        depth=6,
        loss_function="RMSE",
        eval_metric="MAE",
        random_seed=RANDOM_STATE,
        verbose=0,
        early_stopping_rounds=50,
    )

    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    eval_pool = Pool(X_test, y_test, cat_features=cat_features)

    model.fit(train_pool, eval_set=eval_pool, use_best_model=True)

    preds = model.predict(X_test)
    metrics = {
        "mae": round(mean_absolute_error(y_test, preds), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
        "r2": round(r2_score(y_test, preds), 4),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(save_path))

    metadata = {
        "model_type": "CatBoostRegressor",
        "target": TARGET,
        "categorical_features": cat_features,
        "numeric_features": [c for c in X.columns if c not in cat_features],
        "metrics": metrics,
    }
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return model, metrics


def load_rating_model(path: Path = RATING_MODEL_PATH) -> CatBoostRegressor:
    """Load saved CatBoost model."""
    model = CatBoostRegressor()
    model.load_model(str(path))
    return model


def predict_rating(
    model: CatBoostRegressor,
    features_df: pd.DataFrame,
    cat_features: list[str] | None = None,
) -> np.ndarray:
    """Predict ratings for new restaurant configurations."""
    if cat_features is None:
        with open(METADATA_PATH, encoding="utf-8") as f:
            meta = json.load(f)
        cat_features = meta.get("categorical_features", [])

    X = features_df.copy()
    for col in cat_features:
        if col in X.columns:
            X[col] = X[col].astype(str)

    pool = Pool(X, cat_features=cat_features)
    preds = model.predict(pool)
    return np.clip(preds, 0, 5)
