"""
AI-Based Restaurant Location Intelligence System
Streamlit Dashboard — run: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import APP_SUBTITLE, APP_TITLE, MAPS_DIR
from src.recommendation.recommendation_engine import (
    RecommendationConfig,
    get_all_categories,
    get_all_cuisines,
)
from src.visualization.eda_charts import (
    plot_area_success_scores,
    plot_best_rated_areas,
    plot_cluster_analysis,
    plot_competition_heatmap,
    plot_cuisine_vs_rating,
    plot_market_segment_analysis,
    plot_rating_distribution,
    plot_restaurant_density,
    plot_top_cuisines,
)
from src.visualization.maps import (
    create_competition_zones_map,
    create_heatmap,
    create_recommendation_map,
    create_restaurant_cluster_map,
    save_map,
)

from app.components.data_loader import (
    get_recommendation_engine,
    load_area_intelligence,
    load_restaurants,
)
from app.components.ui_styles import (
    apply_custom_styles,
    render_header,
    render_kpi_row,
    render_success_meter,
)

# Page config
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_styles()


def sidebar_filters(restaurants: pd.DataFrame) -> RecommendationConfig:
    """Sidebar input controls."""
    st.sidebar.markdown("## 🎯 Location Finder")
    st.sidebar.markdown("Configure your restaurant concept")

    cuisines = get_all_cuisines(restaurants)
    categories = get_all_categories(restaurants)

    cuisine = st.sidebar.selectbox(
        "Cuisine Type",
        cuisines,
        index=cuisines.index("Biryani") if "Biryani" in cuisines else 0,
    )
    category = st.sidebar.selectbox(
        "Restaurant Category",
        categories,
        index=categories.index("Restaurant") if "Restaurant" in categories else 0,
    )
    min_rating = st.sidebar.slider(
        "Minimum Expected Rating",
        min_value=3.0,
        max_value=4.8,
        value=3.5,
        step=0.1,
        help="Filter areas below this predicted rating threshold.",
    )
    top_n = st.sidebar.slider("Top Areas to Show", 5, 20, 10)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "This system uses **CatBoost**, **KMeans**, and **DBSCAN** "
        "to analyze Chennai's restaurant market and recommend optimal locations."
    )

    return RecommendationConfig(
        cuisine=cuisine,
        category=category,
        min_rating_threshold=min_rating,
        top_n=top_n,
    )


def tab_overview(restaurants, area_features, config, engine):
    """Executive overview tab."""
    insights = engine.get_business_insights(config)
    recs = engine.recommend_areas(config)

    render_kpi_row(
        {
            "Restaurants": f"{len(restaurants):,}",
            "Areas": f"{len(area_features):,}",
            "Avg Rating": f"{restaurants['dining_rating'].mean():.2f}",
            "Best Area": insights.get("best_area", "N/A")[:15],
        }
    )

    st.markdown("---")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📊 Market Overview")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_rating_distribution(restaurants), use_container_width=True)
        with c2:
            st.plotly_chart(plot_market_segment_analysis(restaurants), use_container_width=True)

    with col2:
        st.subheader("💡 AI Insights")
        if "message" in insights:
            st.warning(insights["message"])
        else:
            st.markdown(
                f"""
                <div class="insight-box">
                <b>Recommended Location:</b> {insights['best_area']}<br><br>
                <b>Success Score:</b> {insights['best_score']:.1f}/100<br>
                <b>Expected Rating:</b> ⭐ {insights['expected_rating']}<br>
                <b>Competition:</b> {insights['competition_level']}<br>
                <b>Success Probability:</b> {insights['success_probability']:.1f}%<br>
                <b>Market Segment:</b> {insights['cluster_label']}
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_success_meter(insights["success_probability"])
            st.markdown(f"**Top 3 Areas:** {', '.join(insights['top_3_areas'])}")

    if not recs.empty:
        st.subheader("🏆 Quick Recommendations Preview")
        display_cols = [
            "area",
            "recommendation_score",
            "expected_rating",
            "competition_level",
            "success_probability",
            "demand_score",
        ]
        st.dataframe(
            recs[display_cols].head(5),
            use_container_width=True,
            hide_index=True,
        )


def tab_eda(restaurants, area_features, clustered):
    """Exploratory data analysis tab."""
    st.subheader("📈 Exploratory Data Analysis")

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.plotly_chart(plot_top_cuisines(restaurants), use_container_width=True)
    with row1_col2:
        st.plotly_chart(plot_best_rated_areas(area_features), use_container_width=True)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.plotly_chart(plot_cuisine_vs_rating(restaurants), use_container_width=True)
    with row2_col2:
        st.plotly_chart(plot_restaurant_density(area_features), use_container_width=True)

    row3_col1, row3_col2 = st.columns(2)
    with row3_col1:
        st.plotly_chart(plot_area_success_scores(area_features), use_container_width=True)
    with row3_col2:
        st.plotly_chart(plot_competition_heatmap(area_features), use_container_width=True)

    if "cluster_label" in clustered.columns:
        st.plotly_chart(plot_cluster_analysis(clustered), use_container_width=True)


def tab_recommendations(config, engine, restaurants):
    """Location recommendation engine tab."""
    st.subheader("🎯 Location Recommendation Engine")
    recs = engine.recommend_areas(config)

    if recs.empty:
        st.warning(
            "No areas match your criteria. Try lowering the minimum rating threshold."
        )
        return

    best = recs.iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best Area", best["area"])
    col2.metric("Success Score", f"{best['recommendation_score']:.1f}")
    col3.metric("Expected Rating", f"⭐ {best['expected_rating']:.2f}")
    col4.metric("Competition", best["competition_level"])

    render_success_meter(float(best["success_probability"]))

    st.markdown("---")
    st.subheader("📋 Ranked Area Recommendations")

    display_df = recs[
        [
            "area",
            "recommendation_score",
            "expected_rating",
            "success_probability",
            "competition_level",
            "demand_score",
            "cuisine_competition_score",
            "avg_area_rating",
            "restaurant_count",
            "top_cuisines",
        ]
    ].copy()
    display_df.columns = [
        "Area",
        "Score",
        "Expected Rating",
        "Success %",
        "Competition",
        "Demand Score",
        "Cuisine Competition",
        "Area Avg Rating",
        "Total Restaurants",
        "Top Cuisines",
    ]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🍴 Nearby Similar Restaurants (Top Area)")
    similar = engine.get_nearby_similar_restaurants(
        best["area"], config.cuisine, n=8
    )
    st.dataframe(similar, use_container_width=True, hide_index=True)

    # Downloadable report
    st.markdown("---")
    st.subheader("📥 Download Report")
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        display_df.to_excel(writer, sheet_name="Recommendations", index=False)
        similar.to_excel(writer, sheet_name="Competitors", index=False)
    buffer.seek(0)
    st.download_button(
        label="Download Excel Report",
        data=buffer,
        file_name=f"location_report_{datetime.now():%Y%m%d_%H%M}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def tab_maps(restaurants, area_features, recs, area_competition):
    """Geospatial visualization tab."""
    st.subheader("🗺️ Chennai Geospatial Intelligence")

    map_type = st.radio(
        "Map View",
        ["Heatmap", "Restaurant Clusters", "Recommended Zones", "Competition Zones"],
        horizontal=True,
    )

    if map_type == "Heatmap":
        m = create_heatmap(restaurants)
    elif map_type == "Restaurant Clusters":
        m = create_restaurant_cluster_map(restaurants)
    elif map_type == "Recommended Zones":
        if recs.empty:
            st.info("Run recommendations first to see recommended zones.")
            m = create_heatmap(restaurants)
        else:
            m = create_recommendation_map(recs, restaurants)
    else:
        comp = area_competition if not area_competition.empty else None
        m = create_competition_zones_map(area_features, comp)

    map_path = save_map(m, f"dashboard_{map_type.lower().replace(' ', '_')}.html")
    st.components.v1.html(m._repr_html_(), height=550, scrolling=True)
    st.caption(f"Map saved to: {map_path}")


def tab_area_explorer(area_features, clustered):
    """Area-level data explorer."""
    st.subheader("🔍 Area Explorer")
    areas = sorted(area_features["area"].unique())
    selected = st.selectbox("Select Area", areas)

    area_row = area_features[area_features["area"] == selected].iloc[0]
    cluster_info = ""
    if "cluster_label" in clustered.columns:
        cl = clustered[clustered["area"] == selected]
        if not cl.empty:
            cluster_info = cl.iloc[0].get("cluster_label", "N/A")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Restaurants", int(area_row["restaurant_count"]))
    c2.metric("Avg Rating", f"{area_row['avg_area_rating']:.2f}")
    c3.metric("Success Score", f"{area_row['area_success_score']:.1f}")
    c4.metric("Competition Density", f"{area_row['competition_density']:.2f}")
    c5.metric("Market Stage", str(area_row.get("market_maturity", "N/A")))

    if cluster_info:
        st.info(f"Market Segment Cluster: **{cluster_info}**")

    st.dataframe(
        area_features[area_features["area"] == selected].T,
        use_container_width=True,
    )


def main():
    render_header(APP_TITLE, APP_SUBTITLE)

    restaurants = load_restaurants()
    area_features, clustered, competition = load_area_intelligence(restaurants)
    config = sidebar_filters(restaurants)
    engine = get_recommendation_engine(
        restaurants, area_features, clustered, competition
    )
    recs = engine.recommend_areas(config)

    tabs = st.tabs(
        [
            "🏠 Overview",
            "📈 Market Analytics",
            "🎯 Recommendations",
            "🗺️ Geo Maps",
            "🔍 Area Explorer",
        ]
    )

    with tabs[0]:
        tab_overview(restaurants, area_features, config, engine)
    with tabs[1]:
        tab_eda(restaurants, area_features, clustered)
    with tabs[2]:
        tab_recommendations(config, engine, restaurants)
    with tabs[3]:
        tab_maps(restaurants, area_features, recs, competition)
    with tabs[4]:
        tab_area_explorer(area_features, clustered)

    st.markdown("---")
    st.caption(
        "AI-Based Restaurant Location Intelligence System | "
        "CatBoost + KMeans + DBSCAN | Chennai Zomato Data"
    )


if __name__ == "__main__":
    main()
