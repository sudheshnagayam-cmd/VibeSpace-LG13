"""Dataset and input validation utilities for VibeSpace."""

from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np
import pandas as pd

from utils.math_utils import FEATURE_COLUMNS, is_zero_vector

MOVIE_REQUIRED_COLUMNS: List[str] = [
    "id",
    "title",
    "release_year",
    "language",
    "genre",
    "description",
    "happiness",
    "energy",
    "emotion",
    "relaxation",
]

SONG_REQUIRED_COLUMNS: List[str] = [
    "id",
    "title",
    "artist",
    "album",
    "release_year",
    "language",
    "genre",
    "description",
    "happiness",
    "energy",
    "emotion",
    "relaxation",
]

VALID_LANGUAGES = {"Telugu", "Hindi", "Tamil", "English"}


def validate_dataset(
    df: pd.DataFrame, category: str
) -> Tuple[bool, List[str], List[str]]:
    """Validate a movies or songs DataFrame against schema and math rules.

    Args:
        df: Loaded dataset DataFrame.
        category: Either 'movie' or 'song'.

    Returns:
        Tuple of (is_valid, errors, warnings).
    """
    errors: List[str] = []
    warnings: List[str] = []

    if category not in {"movie", "song"}:
        return False, [f"Unknown dataset category: {category}"], warnings

    if df is None or df.empty:
        return False, [f"The {category} dataset is empty."], warnings

    required = MOVIE_REQUIRED_COLUMNS if category == "movie" else SONG_REQUIRED_COLUMNS
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required {category} columns: {', '.join(missing_cols)}")
        return False, errors, warnings

    # Unique IDs
    if df["id"].isna().any():
        errors.append(f"Found missing ID values in {category} dataset.")
    elif df["id"].astype(str).duplicated().any():
        dups = df.loc[df["id"].astype(str).duplicated(), "id"].tolist()
        errors.append(f"Duplicate IDs in {category} dataset: {dups[:5]}")

    # Required text fields
    text_fields = ["title", "language", "genre"]
    if category == "song":
        text_fields.extend(["artist", "album"])
    for field in text_fields:
        empty_mask = df[field].isna() | (df[field].astype(str).str.strip() == "")
        if empty_mask.any():
            errors.append(
                f"Found {int(empty_mask.sum())} missing value(s) in '{field}' ({category} dataset)."
            )

    # Language check (warning if outside primary 4)
    invalid_langs = set(df["language"].dropna().astype(str).str.strip()) - VALID_LANGUAGES
    if invalid_langs:
        warnings.append(
            f"Unexpected languages in {category} dataset: {', '.join(sorted(invalid_langs))}"
        )

    # Numeric release_year check
    years = pd.to_numeric(df["release_year"], errors="coerce")
    if years.isna().any():
        errors.append(f"Non-numeric release_year detected in {category} dataset.")

    # Numeric mood ratings between 0 and 10
    for col in FEATURE_COLUMNS:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().any():
            errors.append(
                f"Feature '{col}' contains non-numeric or missing values in {category} dataset."
            )
            continue
        out_of_bounds = (series < 0.0) | (series > 10.0)
        if out_of_bounds.any():
            errors.append(
                f"Feature '{col}' has {int(out_of_bounds.sum())} value(s) outside [0, 10]."
            )

    # Check zero-magnitude vectors if numeric features passed
    if not any("Feature '" in e for e in errors):
        matrix = df[FEATURE_COLUMNS].astype(np.float64).to_numpy()
        norms = np.linalg.norm(matrix, axis=1)
        zero_count = int(np.sum(norms <= 1e-8))
        if zero_count > 0:
            errors.append(
                f"Found {zero_count} zero-magnitude mood vector(s) in {category} dataset."
            )

    return len(errors) == 0, errors, warnings


def validate_user_vector(vector: Sequence[float]) -> Tuple[bool, str]:
    """Validate that a user mood vector is 4D, finite, in [0, 10], and nonzero."""
    try:
        arr = np.asarray(vector, dtype=np.float64)
    except Exception:
        return False, "Mood vector must contain valid numeric values."
    if arr.shape != (4,):
        return False, f"Mood vector must have 4 dimensions, got shape {arr.shape}."
    if not np.all(np.isfinite(arr)):
        return False, "Mood vector contains invalid (NaN/Inf) values."
    if np.any(arr < 0.0) or np.any(arr > 10.0):
        return False, "All mood ratings must be between 0 and 10."
    if is_zero_vector(arr):
        return (
            False,
            "Your mood vector is [0, 0, 0, 0]. Because a zero vector has magnitude 0, "
            "cosine similarity is undefined (division by zero). Please raise at least one mood slider above 0.",
        )
    return True, ""
