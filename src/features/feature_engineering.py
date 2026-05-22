"""Advanced business feature engineering at restaurant and area levels."""

from __future__ import annotations

import pandas as pd

from src.config import PREMIUM_RATING_THRESHOLD
from src.utils.helpers import extract_all_cuisines, normalize_score


def build_area_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate restaurant data to area-level business intelligence features.
    """
    area_stats = (
        df.groupby("area")
        .agg(
            restaurant_count=("restaurant_name", "count"),
            avg_area_rating=("dining_rating", "mean"),
            median_rating=("dining_rating", "median"),
            rating_std=("dining_rating", "std"),
            premium_restaurant_ratio=("is_premium", "mean"),
            delivery_ratio=("has_delivery", "mean"),
            parking_ratio=("has_parking", "mean"),
            avg_feature_count=("feature_count", "mean"),
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            category_diversity=("category", "nunique"),
        )
        .reset_index()
    )

    area_stats["rating_std"] = area_stats["rating_std"].fillna(0)

    # Cuisine diversity per area
    cuisine_diversity = _compute_cuisine_diversity(df)
    area_stats = area_stats.merge(cuisine_diversity, on="area", how="left")

    # Competition density (restaurants per sq unit proxy)
    area_stats["competition_density"] = _compute_competition_density(area_stats)

    # Cuisine popularity at city level for scoring
    city_cuisine_pop = _city_cuisine_popularity(df)
    area_cuisine_scores = _area_cuisine_popularity_scores(df, city_cuisine_pop)
    area_stats = area_stats.merge(area_cuisine_scores, on="area", how="left")

    # Composite business scores
    area_stats["demand_score"] = normalize_score(area_stats["restaurant_count"])
    area_stats["quality_score"] = normalize_score(area_stats["avg_area_rating"])
    area_stats["competition_score"] = normalize_score(
        area_stats["competition_density"], invert=False
    )
    area_stats["opportunity_score"] = normalize_score(
        area_stats["avg_area_rating"] / (area_stats["competition_density"] + 1),
    )

    area_stats["area_success_score"] = (
        0.30 * area_stats["quality_score"]
        + 0.25 * area_stats["demand_score"]
        + 0.25 * area_stats["opportunity_score"]
        + 0.20 * (100 - area_stats["competition_score"])
    ).round(2)

    area_stats["market_maturity"] = pd.cut(
        area_stats["restaurant_count"],
        bins=[0, 20, 50, 100, float("inf")],
        labels=["Emerging", "Growing", "Mature", "Saturated"],
    ).astype(str)

    return area_stats.sort_values("area_success_score", ascending=False)


def build_restaurant_ml_features(df: pd.DataFrame, area_features: pd.DataFrame) -> pd.DataFrame:
    """Merge area-level features into restaurant records for ML."""
    area_cols = area_features.rename(
        columns={"restaurant_count": "restaurant_count_per_area"}
    )
    merge_cols = [
        "area",
        "restaurant_count_per_area",
        "avg_area_rating",
        "competition_density",
        "premium_restaurant_ratio",
        "cuisine_diversity",
        "demand_score",
        "area_success_score",
        "cuisine_popularity_score",
    ]
    merged = df.merge(area_cols[merge_cols], on="area", how="left")
    merged["cuisine_popularity_score_row"] = (
        merged["primary_cuisine"].map(_city_cuisine_popularity(df)).fillna(0) * 100
    )
    return merged


def get_cuisine_area_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Count restaurants by area and primary cuisine."""
    return (
        df.groupby(["area", "primary_cuisine"])
        .size()
        .reset_index(name="count")
    )


def get_cuisine_demand_by_area(
    df: pd.DataFrame, target_cuisine: str
) -> pd.DataFrame:
    """Compute demand metrics for a specific cuisine per area (vectorized)."""
    cuisine_lower = target_cuisine.lower()
    mask = (df["primary_cuisine"].str.lower() == cuisine_lower) | df[
        "cuisine"
    ].str.lower().str.contains(cuisine_lower, na=False)

    subset = df.loc[mask]
    if subset.empty:
        return pd.DataFrame(columns=["area", "cuisine_count", "avg_cuisine_rating"])

    return (
        subset.groupby("area", observed=True)
        .agg(
            cuisine_count=("restaurant_name", "count"),
            avg_cuisine_rating=("dining_rating", "mean"),
        )
        .reset_index()
    )


def _compute_competition_density(area_stats: pd.DataFrame) -> pd.Series:
    """Proxy for competition using restaurant count normalized by rating variance."""
    density = area_stats["restaurant_count"] / (area_stats["rating_std"] + 0.5)
    return density.round(4)


def _compute_cuisine_diversity(df: pd.DataFrame) -> pd.DataFrame:
    """Unique cuisine count per area."""
    rows = []
    for area, group in df.groupby("area"):
        cuisines = set()
        for c in group["cuisine"]:
            cuisines.update(extract_all_cuisines(c))
        rows.append({"area": area, "cuisine_diversity": len(cuisines)})
    return pd.DataFrame(rows)


def _city_cuisine_popularity(df: pd.DataFrame) -> dict[str, float]:
    """Global cuisine frequency scores (0-1)."""
    counts: dict[str, int] = {}
    for c in df["cuisine"]:
        for cuisine in extract_all_cuisines(c):
            counts[cuisine] = counts.get(cuisine, 0) + 1
    max_count = max(counts.values()) if counts else 1
    return {k: v / max_count for k, v in counts.items()}


def _area_cuisine_popularity_scores(
    df: pd.DataFrame, city_pop: dict[str, float]
) -> pd.DataFrame:
    """Average cuisine popularity score per area."""
    area_scores = []
    for area, group in df.groupby("area"):
        scores = []
        for c in group["primary_cuisine"]:
            scores.append(city_pop.get(c, 0))
        area_scores.append(
            {
                "area": area,
                "cuisine_popularity_score": round(sum(scores) / max(len(scores), 1) * 100, 2),
            }
        )
    return pd.DataFrame(area_scores)


def add_cuisine_competition_features(
    area_features: pd.DataFrame,
    df: pd.DataFrame,
    target_cuisine: str,
    target_category: str | None = None,
) -> pd.DataFrame:
    """Add cuisine-specific competition and gap scores for recommendations."""
    cuisine_demand = get_cuisine_demand_by_area(df, target_cuisine)
    result = area_features.merge(cuisine_demand, on="area", how="left")
    result["cuisine_count"] = result["cuisine_count"].fillna(0)
    result["avg_cuisine_rating"] = result["avg_cuisine_rating"].fillna(
        result["avg_area_rating"]
    )

    # Lower cuisine count = lower competition for that cuisine
    result["cuisine_competition_score"] = normalize_score(
        result["cuisine_count"], invert=False
    )
    result["cuisine_gap_score"] = normalize_score(
        result["restaurant_count"] - result["cuisine_count"]
    )

    if target_category:
        cat_counts = (
            df[df["category"] == target_category]
            .groupby("area")
            .size()
            .reset_index(name="category_count")
        )
        result = result.merge(cat_counts, on="area", how="left")
        result["category_count"] = result["category_count"].fillna(0)
    else:
        result["category_count"] = 0

    premium_by_area = (
        df.loc[df["dining_rating"] >= PREMIUM_RATING_THRESHOLD]
        .groupby("area", observed=True)["is_premium"]
        .mean()
    )
    result["premium_ratio"] = (
        result["area"].map(premium_by_area).fillna(result["premium_restaurant_ratio"])
    )

    return result
