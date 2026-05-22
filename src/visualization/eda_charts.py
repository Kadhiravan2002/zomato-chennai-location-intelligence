"""Plotly-based exploratory data analysis visualizations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils.helpers import extract_all_cuisines


CHART_TEMPLATE = "plotly_white"
COLOR_SCALE = "RdYlGn"


def plot_top_cuisines(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Bar chart of most popular cuisines in Chennai."""
    counts: dict[str, int] = {}
    for c in df["cuisine"]:
        for cuisine in extract_all_cuisines(c):
            counts[cuisine] = counts.get(cuisine, 0) + 1

    cuisine_df = (
        pd.DataFrame(list(counts.items()), columns=["cuisine", "count"])
        .sort_values("count", ascending=False)
        .head(top_n)
    )

    fig = px.bar(
        cuisine_df,
        x="count",
        y="cuisine",
        orientation="h",
        title=f"Top {top_n} Cuisines in Chennai",
        color="count",
        color_continuous_scale="Viridis",
        template=CHART_TEMPLATE,
    )
    fig.update_layout(height=500, showlegend=False, yaxis={"categoryorder": "total ascending"})
    return fig


def plot_best_rated_areas(area_features: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of highest rated areas."""
    top = area_features.nlargest(top_n, "avg_area_rating")
    fig = px.bar(
        top,
        x="avg_area_rating",
        y="area",
        orientation="h",
        color="avg_area_rating",
        color_continuous_scale=COLOR_SCALE,
        title=f"Top {top_n} Best Rated Areas",
        template=CHART_TEMPLATE,
    )
    fig.update_layout(height=500, yaxis={"categoryorder": "total ascending"})
    return fig


def plot_cuisine_vs_rating(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Box plot of ratings by primary cuisine."""
    top_cuisines = df["primary_cuisine"].value_counts().head(top_n).index
    subset = df[df["primary_cuisine"].isin(top_cuisines)]
    fig = px.box(
        subset,
        x="primary_cuisine",
        y="dining_rating",
        color="primary_cuisine",
        title="Cuisine vs Dining Rating Distribution",
        template=CHART_TEMPLATE,
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-45, height=450)
    return fig


def plot_restaurant_density(area_features: pd.DataFrame, top_n: int = 20) -> go.Figure:
    """Restaurant count by area."""
    top = area_features.nlargest(top_n, "restaurant_count")
    fig = px.bar(
        top,
        x="area",
        y="restaurant_count",
        color="restaurant_count",
        color_continuous_scale="Blues",
        title=f"Restaurant Density — Top {top_n} Areas",
        template=CHART_TEMPLATE,
    )
    fig.update_layout(xaxis_tickangle=-45, height=450)
    return fig


def plot_market_segment_analysis(df: pd.DataFrame) -> go.Figure:
    """Pie + bar for market segment distribution."""
    seg = df["category"].value_counts().reset_index()
    seg.columns = ["segment", "count"]
    fig = px.pie(
        seg,
        values="count",
        names="segment",
        title="Market Segment Distribution",
        hole=0.4,
        template=CHART_TEMPLATE,
    )
    fig.update_layout(height=400)
    return fig


def plot_area_success_scores(area_features: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Area success score ranking."""
    top = area_features.nlargest(top_n, "area_success_score")
    fig = px.scatter(
        top,
        x="avg_area_rating",
        y="restaurant_count",
        size="area_success_score",
        color="area_success_score",
        hover_name="area",
        color_continuous_scale=COLOR_SCALE,
        title="Area Success Score — Rating vs Density",
        labels={
            "avg_area_rating": "Avg Rating",
            "restaurant_count": "Restaurant Count",
        },
        template=CHART_TEMPLATE,
    )
    fig.update_layout(height=450)
    return fig


def plot_cluster_analysis(clustered_areas: pd.DataFrame) -> go.Figure:
    """Cluster distribution visualization."""
    if "cluster_label" not in clustered_areas.columns:
        return go.Figure()

    summary = clustered_areas.groupby("cluster_label").size().reset_index(name="count")
    fig = px.treemap(
        summary,
        path=["cluster_label"],
        values="count",
        title="Area Market Segments (KMeans Clusters)",
        template=CHART_TEMPLATE,
    )
    fig.update_layout(height=400)
    return fig


def plot_competition_heatmap(area_features: pd.DataFrame) -> go.Figure:
    """Competition vs opportunity scatter."""
    fig = px.scatter(
        area_features,
        x="competition_density",
        y="opportunity_score",
        size="restaurant_count",
        color="area_success_score",
        hover_name="area",
        color_continuous_scale=COLOR_SCALE,
        title="Competition Density vs Market Opportunity",
        template=CHART_TEMPLATE,
    )
    fig.update_layout(height=450)
    return fig


def plot_rating_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of dining ratings."""
    fig = px.histogram(
        df,
        x="dining_rating",
        nbins=30,
        title="Dining Rating Distribution",
        color_discrete_sequence=["#E23744"],
        template=CHART_TEMPLATE,
    )
    fig.update_layout(height=350)
    return fig
