"""Data loading and cleaning pipeline."""

from __future__ import annotations

import re

import pandas as pd

from src.config import COL_RENAME, RAW_DATA_FILE
from src.utils.helpers import extract_primary_cuisine


def load_raw_data(path=None) -> pd.DataFrame:
    """Load raw Zomato Chennai dataset."""
    path = path or RAW_DATA_FILE
    df = pd.read_csv(path)
    return df


def clean_restaurant_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize restaurant-level records.

    Steps:
    - Rename columns
    - Normalize text fields
    - Validate coordinates and ratings
    - Derive primary cuisine
    """
    data = df.copy()
    data = data.rename(columns=COL_RENAME)

    # Text normalization
    for col in ["restaurant_name", "area", "category", "cuisine", "address"]:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()

    # Standardize area names
    data["area"] = data["area"].apply(_normalize_area_name)

    # Rating cleanup
    data["dining_rating"] = pd.to_numeric(data["dining_rating"], errors="coerce")
    data = data[(data["dining_rating"] >= 0) & (data["dining_rating"] <= 5)]
    data["dining_rating"] = data["dining_rating"].round(1)

    # Coordinates - Chennai bounding box (approximate)
    data["latitude"] = pd.to_numeric(data["latitude"], errors="coerce")
    data["longitude"] = pd.to_numeric(data["longitude"], errors="coerce")
    data = data.dropna(subset=["latitude", "longitude"])
    data = data[
        (data["latitude"].between(12.7, 13.3))
        & (data["longitude"].between(80.0, 80.4))
    ]

    # Derived fields
    data["primary_cuisine"] = data["cuisine"].apply(extract_primary_cuisine)
    data["feature_count"] = data["features"].apply(
        lambda x: len(str(x).split(",")) if pd.notna(x) else 0
    )
    data["is_premium"] = (data["dining_rating"] >= 4.2).astype(int)
    data["has_delivery"] = data["features"].str.contains(
        "Home Delivery", case=False, na=False
    ).astype(int)
    data["has_parking"] = data["features"].str.contains(
        "Parking", case=False, na=False
    ).astype(int)

    # Drop duplicates
    data = data.drop_duplicates(
        subset=["restaurant_name", "area", "latitude", "longitude"]
    ).reset_index(drop=True)

    return data


def _normalize_area_name(area: str) -> str:
    """Clean area/location labels."""
    if pd.isna(area):
        return "Unknown"
    area = str(area).strip()
    area = re.sub(r"\s+", " ", area)
    area = area.replace(" ,", ",").replace(" .", ".")
    return area.title() if area.isupper() else area


def run_cleaning_pipeline(
    input_path=None, output_path=None
) -> pd.DataFrame:
    """Execute full cleaning pipeline."""
    from src.config import PROCESSED_DATA_FILE

    raw = load_raw_data(input_path)
    cleaned = clean_restaurant_data(raw)

    if output_path is not None or PROCESSED_DATA_FILE:
        out = output_path or PROCESSED_DATA_FILE
        out.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out, index=False)

    return cleaned
