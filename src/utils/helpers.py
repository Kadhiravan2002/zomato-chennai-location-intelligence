"""Shared utility functions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_dir(path: Path) -> Path:
    """Create directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save dictionary to JSON file."""
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: Path) -> dict[str, Any]:
    """Load JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_primary_cuisine(cuisine_str: str) -> str:
    """Return first cuisine from comma-separated list."""
    if pd.isna(cuisine_str) or not str(cuisine_str).strip():
        return "Unknown"
    return str(cuisine_str).split(",")[0].strip()


def extract_all_cuisines(cuisine_str: str) -> list[str]:
    """Parse all cuisines from a restaurant record."""
    if pd.isna(cuisine_str):
        return []
    return [c.strip() for c in str(cuisine_str).split(",") if c.strip()]


def normalize_score(series: pd.Series, invert: bool = False) -> pd.Series:
    """Min-max normalize to 0-100 scale."""
    s = series.astype(float)
    min_v, max_v = s.min(), s.max()
    if max_v == min_v:
        out = pd.Series(50.0, index=s.index)
    else:
        out = (s - min_v) / (max_v - min_v) * 100
    if invert:
        out = 100 - out
    return out.round(2)


def clip_rating(rating: float) -> float:
    """Clip rating to valid Zomato range."""
    return float(np.clip(rating, 0.0, 5.0))


def format_percent(value: float) -> str:
    """Format float as percentage string."""
    return f"{value:.1f}%"
