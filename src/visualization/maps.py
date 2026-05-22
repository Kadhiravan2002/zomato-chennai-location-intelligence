"""Folium geospatial map visualizations for Chennai."""

from __future__ import annotations

from pathlib import Path

import folium
from folium.plugins import HeatMap, MarkerCluster
import pandas as pd

from src.config import CHENNAI_CENTER, MAPS_DIR


def create_base_map(center=CHENNAI_CENTER, zoom: int = 11) -> folium.Map:
    """Initialize Chennai base map."""
    return folium.Map(location=center, zoom_start=zoom, tiles="CartoDB positron")


def create_restaurant_cluster_map(
    df: pd.DataFrame,
    sample_size: int = 2000,
) -> folium.Map:
    """Map all restaurants with marker clustering."""
    m = create_base_map()
    cluster = MarkerCluster(name="Restaurants").add_to(m)

    sample = df.sample(min(sample_size, len(df)), random_state=42)
    for _, row in sample.iterrows():
        popup = (
            f"<b>{row['restaurant_name']}</b><br>"
            f"Cuisine: {row['primary_cuisine']}<br>"
            f"Rating: {row['dining_rating']}<br>"
            f"Area: {row['area']}"
        )
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(popup, max_width=250),
            icon=folium.Icon(color="red", icon="cutlery", prefix="fa"),
        ).add_to(cluster)

    folium.LayerControl().add_to(m)
    return m


def create_heatmap(df: pd.DataFrame, sample_size: int = 5000) -> folium.Map:
    """Restaurant density heatmap."""
    m = create_base_map()
    sample = df.sample(min(sample_size, len(df)), random_state=42)
    heat_data = sample[["latitude", "longitude"]].values.tolist()
    HeatMap(heat_data, radius=15, blur=20, max_zoom=13).add_to(m)
    return m


def create_recommendation_map(
    recommendations: pd.DataFrame,
    df: pd.DataFrame,
    top_n: int = 10,
) -> folium.Map:
    """Highlight recommended business zones."""
    m = create_base_map()
    top_recs = recommendations.head(top_n)

    for _, row in top_recs.iterrows():
        area_data = df[df["area"] == row["area"]]
        if area_data.empty:
            continue
        lat = area_data["latitude"].median()
        lon = area_data["longitude"].median()
        score = row.get("recommendation_score", 0)
        radius = max(500, min(3000, score * 30))

        folium.CircleMarker(
            location=[lat, lon],
            radius=12,
            popup=(
                f"<b>{row['area']}</b><br>"
                f"Score: {score}<br>"
                f"Expected Rating: {row.get('expected_rating', 'N/A')}<br>"
                f"Competition: {row.get('competition_level', 'N/A')}"
            ),
            color="#1a9850",
            fill=True,
            fill_color="#66c2a5",
            fill_opacity=0.7,
        ).add_to(m)

        folium.Circle(
            location=[lat, lon],
            radius=radius,
            color="#1a9850",
            fill=True,
            fill_opacity=0.15,
        ).add_to(m)

    return m


def create_competition_zones_map(
    area_features: pd.DataFrame,
    area_competition: pd.DataFrame | None = None,
) -> folium.Map:
    """Show high demand and low competition zones."""
    m = create_base_map()

    merged = area_features.copy()
    if area_competition is not None:
        merged = merged.merge(area_competition, on="area", how="left")

    # High demand areas
    demand_threshold = merged["demand_score"].quantile(0.75)
    high_demand = merged[merged["demand_score"] >= demand_threshold]

    for _, row in high_demand.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=8,
            popup=f"<b>{row['area']}</b><br>High Demand Zone",
            color="blue",
            fill=True,
            fill_opacity=0.6,
        ).add_to(m)

    # Low competition
    if "low_competition_ratio" in merged.columns:
        low_thresh = merged["low_competition_ratio"].quantile(0.75)
        low_comp = merged[merged["low_competition_ratio"] >= low_thresh]
        for _, row in low_comp.iterrows():
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=8,
                popup=f"<b>{row['area']}</b><br>Low Competition Zone",
                color="green",
                fill=True,
                fill_opacity=0.6,
            ).add_to(m)

    return m


def save_map(m: folium.Map, filename: str) -> Path:
    """Save folium map to HTML file."""
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    path = MAPS_DIR / filename
    m.save(str(path))
    return path
