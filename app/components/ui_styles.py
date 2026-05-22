"""Custom CSS and UI helpers for Streamlit dashboard."""

import streamlit as st


def apply_custom_styles() -> None:
    """Inject modern startup-style CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .main-header {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            margin-bottom: 1.5rem;
            color: white;
        }
        .main-header h1 {
            color: #ffffff !important;
            font-size: 1.8rem !important;
            margin: 0 !important;
        }
        .main-header p {
            color: #a8dadc !important;
            margin: 0.3rem 0 0 0 !important;
        }

        .kpi-card {
            background: #ffffff;
            border: 1px solid #e8ecf1;
            border-radius: 10px;
            padding: 1.2rem;
            text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        }
        .kpi-value {
            font-size: 2rem;
            font-weight: 700;
            color: #e23744;
        }
        .kpi-label {
            font-size: 0.85rem;
            color: #6c757d;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .insight-box {
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            border-left: 4px solid #e23744;
            padding: 1rem 1.2rem;
            border-radius: 0 8px 8px 0;
            margin: 0.5rem 0;
        }

        .success-meter {
            background: #e9ecef;
            border-radius: 20px;
            height: 24px;
            overflow: hidden;
        }
        .success-fill {
            background: linear-gradient(90deg, #e23744, #ff6b6b);
            height: 100%;
            border-radius: 20px;
            transition: width 0.5s;
        }

        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        }
        div[data-testid="stSidebar"] * {
            color: #f1f1f1 !important;
        }
        div[data-testid="stSidebar"] .stSelectbox label,
        div[data-testid="stSidebar"] .stSlider label,
        div[data-testid="stSidebar"] h1, 
        div[data-testid="stSidebar"] h2,
        div[data-testid="stSidebar"] h3 {
            color: #f1f1f1 !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 10px 20px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, subtitle: str) -> None:
    """Render branded page header."""
    st.markdown(
        f"""
        <div class="main-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(metrics: dict) -> None:
    """Render KPI metric cards in a row."""
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics.items()):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_success_meter(probability: float) -> None:
    """Visual success probability meter."""
    st.markdown(
        f"""
        <p><b>Success Probability</b></p>
        <div class="success-meter">
            <div class="success-fill" style="width: {probability}%;"></div>
        </div>
        <p style="text-align:right; color:#e23744; font-weight:600;">{probability:.1f}%</p>
        """,
        unsafe_allow_html=True,
    )
