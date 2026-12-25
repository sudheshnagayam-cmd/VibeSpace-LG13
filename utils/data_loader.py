"""Safe dataset loading helpers for VibeSpace."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

from utils.math_utils import FEATURE_COLUMNS
from utils.validators import validate_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MOVIES_CSV_PATH = PROJECT_ROOT / "data" / "movies.csv"
SONGS_CSV_PATH = PROJECT_ROOT / "data" / "songs.csv"


def _clean_dataframe(df: pd.DataFrame, category: str) -> pd.DataFrame:
    """Standardize column types, add metadata fields, and keep API IDs clean."""
    cleaned = df.copy()
    cleaned["category"] = category
    cleaned["id"] = cleaned["id"].astype(str).str.strip()
    cleaned["title"] = cleaned["title"].astype(str).str.strip()
    cleaned["language"] = cleaned["language"].astype(str).str.strip()
    cleaned["genre"] = cleaned["genre"].astype(str).str.strip()
    cleaned["description"] = cleaned["description"].astype("object").fillna("").astype(str).str.strip()
    cleaned["release_year"] = pd.to_numeric(cleaned["release_year"], errors="coerce").fillna(0).astype(int)

    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype(np.float64)

    if category == "movie":
        if "optional_tmdb_id" not in cleaned.columns:
            cleaned["optional_tmdb_id"] = ""
        cleaned["optional_tmdb_id"] = (
            cleaned["optional_tmdb_id"].astype("object").fillna("").astype(str).str.strip()
        )
        cleaned["optional_tmdb_id"] = cleaned["optional_tmdb_id"].replace("nan", "")
        cleaned["artist"] = ""
        cleaned["album"] = ""
    else:
        cleaned["artist"] = cleaned["artist"].astype(str).str.strip()
        cleaned["album"] = cleaned["album"].astype(str).str.strip()
        if "optional_spotify_id" not in cleaned.columns:
            cleaned["optional_spotify_id"] = ""
        cleaned["optional_spotify_id"] = (
            cleaned["optional_spotify_id"].astype("object").fillna("").astype(str).str.strip()
        )
        cleaned["optional_spotify_id"] = cleaned["optional_spotify_id"].replace("nan", "")
        cleaned["optional_tmdb_id"] = ""

    return cleaned


def load_csv_raw(path: Path, category: str) -> Tuple[pd.DataFrame, bool, list[str], list[str]]:
    """Load and validate a CSV dataset without requiring Streamlit context."""
    if not path.exists():
        return (
            pd.DataFrame(),
            False,
            [f"Dataset file not found: {path.name}"],
            [],
        )
    try:
        raw_df = pd.read_csv(path)
    except Exception as exc:
        return (
            pd.DataFrame(),
            False,
            [f"Failed to read {path.name}: {exc}"],
            [],
        )
    is_valid, errors, warnings = validate_dataset(raw_df, category)
    if not is_valid:
        return pd.DataFrame(), False, errors, warnings
    return _clean_dataframe(raw_df, category), True, [], warnings


def load_all_datasets() -> Dict[str, object]:
    """Load both datasets and return dataframes plus validation diagnostics."""
    movies_df, m_ok, m_err, m_warn = load_csv_raw(MOVIES_CSV_PATH, "movie")
    songs_df, s_ok, s_err, s_warn = load_csv_raw(SONGS_CSV_PATH, "song")
    return {
        "movies": movies_df,
        "songs": songs_df,
        "movies_valid": m_ok,
        "songs_valid": s_ok,
        "errors": m_err + s_err,
        "warnings": m_warn + s_warn,
    }


def get_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract the N x 4 float64 feature matrix from a dataset DataFrame."""
    if df is None or df.empty:
        return np.empty((0, len(FEATURE_COLUMNS)), dtype=np.float64)
    return df[FEATURE_COLUMNS].astype(np.float64).to_numpy()


def load_cached_datasets() -> Dict[str, object]:
    """Load datasets using Streamlit's data cache when running inside Streamlit."""
    try:
        import streamlit as st

        @st.cache_data(show_spinner=False)
        def _cached() -> Dict[str, object]:
            return load_all_datasets()

        return _cached()
    except Exception:
        return load_all_datasets()
