"""Area recommendation and business opportunity scoring engine."""

from __future__ import annotations

import re
from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.config import PREMIUM_RATING_THRESHOLD
from src.features.feature_engineering import add_cuisine_competition_features
from src.modeling.rating_predictor import load_rating_model, predict_rating
from src.utils.helpers import normalize_score

# Venue-style area labels to exclude from neighborhood recommendations
_VENUE_KEYWORDS = (
    "hotel", "complex", "mall", "cinemas", "resort", "tower",
    "palace", "park,", "grt", "itc ", "taj ", "leela", "raintree",
    "crowne", "somerset", "marriott", "hyatt", "hilton", "radisson",
)
_VENUE_PATTERN = re.compile("|".join(re.escape(k) for k in _VENUE_KEYWORDS), re.IGNORECASE)

_TOP_CUISINES_N = 5


def _build_top_cuisines_lookup(
    restaurants: pd.DataFrame, n: int = _TOP_CUISINES_N
) -> dict[str, str]:
    """
    Precompute top-N primary cuisines per area (single groupby pass).

    Returns area -> comma-separated cuisine string.
    """
    if restaurants.empty or "area" not in restaurants.columns:
        return {}

    counts = (
        restaurants.groupby(["area", "primary_cuisine"], observed=True, sort=False)
        .size()
        .reset_index(name="count")
    )
    counts["rank"] = counts.groupby("area", sort=False)["count"].rank(
        method="first", ascending=False
    )
    top = counts.loc[counts["rank"] <= n, ["area", "primary_cuisine"]]
    return (
        top.groupby("area", sort=False)["primary_cuisine"]
        .agg(", ".join)
        .to_dict()
    )


@dataclass
class RecommendationConfig:
    cuisine: str
    category: str
    min_rating_threshold: float = 4.0
    top_n: int = 10


class LocationRecommendationEngine:
    """Score and rank Chennai areas for new restaurant openings."""

    def __init__(
        self,
        restaurants: pd.DataFrame,
        area_features: pd.DataFrame,
        clustered_areas: pd.DataFrame | None = None,
        area_competition: pd.DataFrame | None = None,
    ):
        self.restaurants = restaurants
        self.area_features = area_features
        self.clustered_areas = (
            area_features if clustered_areas is None else clustered_areas
        )
        self.area_competition = area_competition
        self._rating_model = None

        # Precomputed lookups (built once, reused on every recommendation)
        self._top_cuisines_by_area = _build_top_cuisines_lookup(restaurants)
        self._city_avg_rating = float(restaurants["dining_rating"].mean())
        self._cuisine_lower = restaurants["cuisine"].str.lower()

        # Deduplicated cluster labels for fast merge
        if "cluster_label" in self.clustered_areas.columns:
            self._cluster_by_area = (
                self.clustered_areas[["area", "cluster_label"]]
                .drop_duplicates(subset=["area"], keep="first")
                .set_index("area")["cluster_label"]
            )
        else:
            self._cluster_by_area = pd.Series(dtype=str)

        # Area-indexed restaurant slices for competitor lookup
        self._restaurants_by_area: dict[str, pd.DataFrame] = {
            area: group
            for area, group in restaurants.groupby("area", sort=False)
        }

    @property
    def rating_model(self):
        if self._rating_model is None:
            try:
                self._rating_model = load_rating_model()
            except Exception:
                self._rating_model = None
        return self._rating_model

    def recommend_areas(self, config: RecommendationConfig) -> pd.DataFrame:
        """Generate ranked area recommendations."""
        scored = self._score_areas(config)

        scored = scored.loc[scored["restaurant_count"] >= 10]
        scored = scored.loc[~scored["area"].str.contains(_VENUE_PATTERN, na=False)]
        scored = scored.loc[scored["expected_rating"] >= config.min_rating_threshold]

        return scored.nlargest(
            config.top_n,
            ["recommendation_score", "expected_rating"],
        )

    def _score_areas(self, config: RecommendationConfig) -> pd.DataFrame:
        """Compute composite recommendation scores per area."""
        base = add_cuisine_competition_features(
            self.area_features,
            self.restaurants,
            config.cuisine,
            config.category,
        )

        if self.area_competition is not None:
            base = base.merge(self.area_competition, on="area", how="left")

        avg_cuisine_rating = base["avg_cuisine_rating"].fillna(base["avg_area_rating"])

        # Vectorized component scores (0-100)
        base["demand_component"] = normalize_score(base["demand_score"])
        base["quality_component"] = normalize_score(base["avg_area_rating"])
        base["cuisine_fit"] = normalize_score(avg_cuisine_rating)
        base["low_competition_bonus"] = normalize_score(base["cuisine_count"], invert=True)

        base["geo_opportunity"] = np.where(
            "low_competition_ratio" in base.columns,
            base["low_competition_ratio"].fillna(0) * 100,
            base["low_competition_bonus"],
        ).round(2)

        base["recommendation_score"] = (
            0.25 * base["demand_component"]
            + 0.20 * base["quality_component"]
            + 0.20 * base["cuisine_fit"]
            + 0.20 * base["low_competition_bonus"]
            + 0.15 * base["geo_opportunity"]
        ).round(2)

        comp_scores = base["cuisine_competition_score"].fillna(50)
        base["competition_level"] = pd.cut(
            comp_scores,
            bins=[-0.1, 33, 66, 100.1],
            labels=["Low", "Medium", "High"],
        ).astype(str)

        base["expected_rating"] = self._predict_area_ratings(base, config, avg_cuisine_rating)
        base["success_probability"] = self._compute_success_probability(base)

        # Map precomputed top cuisines (no per-row filtering)
        base["top_cuisines"] = base["area"].map(self._top_cuisines_by_area).fillna("N/A")

        if not self._cluster_by_area.empty:
            base["cluster_label"] = base["area"].map(self._cluster_by_area)

        return base.sort_values(
            ["recommendation_score", "expected_rating"],
            ascending=[False, False],
            kind="mergesort",
        )

    def _predict_area_ratings(
        self,
        areas: pd.DataFrame,
        config: RecommendationConfig,
        avg_cuisine_rating: pd.Series | None = None,
    ) -> pd.Series:
        """Predict expected rating for new restaurant in each area (vectorized)."""
        if avg_cuisine_rating is None:
            avg_cuisine_rating = areas["avg_cuisine_rating"].fillna(areas["avg_area_rating"])

        historical = avg_cuisine_rating

        if self.rating_model is None:
            predicted = historical * 0.6 + areas["avg_area_rating"] * 0.4
            return predicted.round(2).clip(0, 5)

        market_maturity = areas["market_maturity"].fillna("Growing") if "market_maturity" in areas.columns else "Growing"
        cuisine_pop = areas["cuisine_popularity_score"].fillna(50) if "cuisine_popularity_score" in areas.columns else 50

        feat_df = pd.DataFrame({
            "area": areas["area"].values,
            "primary_cuisine": config.cuisine,
            "category": config.category,
            "market_maturity": market_maturity,
            "feature_count": 3,
            "has_delivery": 1,
            "has_parking": 0,
            "restaurant_count_per_area": areas["restaurant_count"].values,
            "avg_area_rating": areas["avg_area_rating"].values,
            "competition_density": areas["competition_density"].values,
            "premium_restaurant_ratio": areas["premium_restaurant_ratio"].values,
            "cuisine_diversity": areas["cuisine_diversity"].values,
            "demand_score": areas["demand_score"].values,
            "area_success_score": areas["area_success_score"].values,
            "cuisine_popularity_score": cuisine_pop,
            "cuisine_popularity_score_row": cuisine_pop,
        })

        try:
            blended = pd.Series(predict_rating(self.rating_model, feat_df), index=areas.index)
        except Exception:
            blended = historical * 0.65 + areas["avg_area_rating"] * 0.35

        expected = np.maximum(blended.to_numpy(), historical.to_numpy() * 0.95)
        return pd.Series(np.round(expected, 2), index=areas.index)

    @staticmethod
    def _compute_success_probability(areas: pd.DataFrame) -> pd.Series:
        """Convert scores to success probability percentage (vectorized)."""
        prob = (
            0.4 * areas["recommendation_score"]
            + 0.35 * (areas["expected_rating"] / 5 * 100)
            + 0.25 * (100 - areas["cuisine_competition_score"].fillna(50))
        ) / 100
        return (prob.clip(0, 1) * 100).round(1)

    def get_nearby_similar_restaurants(
        self, area: str, cuisine: str, n: int = 8
    ) -> pd.DataFrame:
        """Find similar restaurants in recommended area (indexed lookup)."""
        area_df = self._restaurants_by_area.get(area)
        if area_df is None or area_df.empty:
            return pd.DataFrame(
                columns=["restaurant_name", "category", "primary_cuisine", "dining_rating", "address"]
            )

        cuisine_lower = cuisine.lower()
        mask = (
            area_df["primary_cuisine"].str.lower() == cuisine_lower
        ) | area_df["cuisine"].str.lower().str.contains(cuisine_lower, na=False)

        similar = area_df.loc[mask]
        if similar.empty:
            similar = area_df

        return similar.nlargest(n, "dining_rating")[
            ["restaurant_name", "category", "primary_cuisine", "dining_rating", "address"]
        ]

    def get_business_insights(self, config: RecommendationConfig) -> dict:
        """Generate executive summary insights."""
        recs = self.recommend_areas(config)
        if recs.empty:
            return {"message": "No areas match your criteria. Try lowering the rating threshold."}

        best = recs.iloc[0]
        cuisine_lower = config.cuisine.lower()
        cuisine_count = int(
            self._cuisine_lower.str.contains(cuisine_lower, na=False).sum()
        )

        return {
            "best_area": best["area"],
            "best_score": float(best["recommendation_score"]),
            "expected_rating": float(best["expected_rating"]),
            "success_probability": float(best["success_probability"]),
            "competition_level": str(best["competition_level"]),
            "total_areas_analyzed": len(self.area_features),
            "city_avg_rating": round(self._city_avg_rating, 2),
            "cuisine_market_size": cuisine_count,
            "top_3_areas": recs["area"].head(3).tolist(),
            "cluster_label": str(best.get("cluster_label", "N/A")),
        }


def get_all_cuisines(restaurants: pd.DataFrame) -> list[str]:
    """Extract sorted unique cuisines for UI dropdown (vectorized split)."""
    exploded = (
        restaurants["cuisine"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )
    return sorted(exploded[exploded != ""].unique().tolist())


def get_all_categories(restaurants: pd.DataFrame) -> list[str]:
    """Extract restaurant categories for UI."""
    return sorted(restaurants["category"].dropna().unique().tolist())
