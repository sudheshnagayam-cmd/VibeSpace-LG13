"""Content-based mathematical recommendation service for VibeSpace.

Completely independent of external APIs (TMDB / Spotify). All rankings are
computed dynamically using vectorized NumPy operations on curated local mood vectors.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from utils.math_utils import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    cosine_similarity_matrix,
    euclidean_distance_matrix,
    explain_match,
    get_mood_tags,
)
from utils.validators import validate_user_vector


def filter_catalog(
    movies_df: pd.DataFrame,
    songs_df: pd.DataFrame,
    category_mode: str = "Both",
    languages: Optional[Sequence[str]] = None,
    genres: Optional[Sequence[str]] = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Combine and filter movie/song catalogs according to user selections."""
    frames: List[pd.DataFrame] = []
    if category_mode in {"Movies", "Movies Only", "Both", "Both Movies & Songs"}:
        if movies_df is not None and not movies_df.empty:
            frames.append(movies_df.copy())
    if category_mode in {"Songs", "Songs Only", "Both", "Both Movies & Songs"}:
        if songs_df is not None and not songs_df.empty:
            frames.append(songs_df.copy())

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    if languages and "All" not in languages:
        lang_set = {str(l).strip() for l in languages}
        combined = combined[combined["language"].isin(lang_set)]

    if genres and "All" not in genres:
        genre_set = {str(g).strip() for g in genres}
        combined = combined[combined["genre"].isin(genre_set)]

    if search_query and search_query.strip():
        q = search_query.strip().lower()
        title_match = combined["title"].astype(str).str.lower().str.contains(q, na=False)
        artist_match = combined["artist"].astype(str).str.lower().str.contains(q, na=False)
        genre_match = combined["genre"].astype(str).str.lower().str.contains(q, na=False)
        combined = combined[title_match | artist_match | genre_match]

    return combined.reset_index(drop=True)


def compute_recommendations(
    catalog_df: pd.DataFrame,
    user_vector: Sequence[float],
    top_n: int = 8,
    ranking_method: str = "cosine",
) -> Dict[str, object]:
    """Rank catalog items against the user's 4D mood vector using NumPy.

    Args:
        catalog_df: Filtered catalog DataFrame containing FEATURE_COLUMNS.
        user_vector: 4D mood vector [happiness, energy, emotion, relaxation].
        top_n: Maximum number of recommendations to return.
        ranking_method: 'cosine' (primary) or 'euclidean' (comparison).

    Returns:
        Dictionary with 'ok', 'error', 'results' (DataFrame), 'all_ranked' (DataFrame),
        'method', and 'user_vector'.
    """
    valid_vec, err_msg = validate_user_vector(user_vector)
    if not valid_vec:
        return {
            "ok": False,
            "error": err_msg,
            "results": pd.DataFrame(),
            "all_ranked": pd.DataFrame(),
            "method": ranking_method,
            "user_vector": np.asarray(user_vector, dtype=np.float64),
        }

    if catalog_df is None or catalog_df.empty:
        return {
            "ok": False,
            "error": "No items match your current filters. Try broadening the language, genre, or category selection.",
            "results": pd.DataFrame(),
            "all_ranked": pd.DataFrame(),
            "method": ranking_method,
            "user_vector": np.asarray(user_vector, dtype=np.float64),
        }

    u = np.asarray(user_vector, dtype=np.float64)
    matrix = catalog_df[FEATURE_COLUMNS].astype(np.float64).to_numpy()
    norms = np.linalg.norm(matrix, axis=1)

    cos_scores = cosine_similarity_matrix(u, matrix)
    euc_dists = euclidean_distance_matrix(u, matrix)

    ranked = catalog_df.copy()
    ranked["vector_magnitude"] = norms
    ranked["cosine_similarity"] = cos_scores
    ranked["match_percent"] = np.clip(cos_scores, 0.0, 1.0) * 100.0
    ranked["euclidean_distance"] = euc_dists
    ranked["is_valid_vector"] = norms > 1e-8

    # Exclude zero-magnitude item vectors cleanly if any ever slip in
    ranked = ranked[ranked["is_valid_vector"]].copy()
    if ranked.empty:
        return {
            "ok": False,
            "error": "All items in the selected subset have zero-magnitude vectors.",
            "results": pd.DataFrame(),
            "all_ranked": pd.DataFrame(),
            "method": ranking_method,
            "user_vector": u,
        }

    # Compute rank under both metrics for side-by-side comparison
    ranked = ranked.sort_values(
        by=["cosine_similarity", "euclidean_distance", "title"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    ranked["cosine_rank"] = np.arange(1, len(ranked) + 1)

    ranked = ranked.sort_values(
        by=["euclidean_distance", "cosine_similarity", "title"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    ranked["euclidean_rank"] = np.arange(1, len(ranked) + 1)

    if ranking_method.lower() == "euclidean":
        ranked = ranked.sort_values(
            by=["euclidean_distance", "cosine_similarity", "title"],
            ascending=[True, False, True],
        ).reset_index(drop=True)
    else:
        ranked = ranked.sort_values(
            by=["cosine_similarity", "euclidean_distance", "title"],
            ascending=[False, True, True],
        ).reset_index(drop=True)

    ranked["rank"] = np.arange(1, len(ranked) + 1)

    n = max(1, min(int(top_n), len(ranked)))
    top_df = ranked.head(n).copy()

    explanations: List[str] = []
    tags_list: List[List[str]] = []
    for _, row in top_df.iterrows():
        vec = [row[c] for c in FEATURE_COLUMNS]
        explanations.append(explain_match(u, vec, feature_labels=FEATURE_LABELS)["summary"])
        tags_list.append(get_mood_tags(vec))

    top_df["match_reason"] = explanations
    top_df["mood_tags"] = tags_list

    return {
        "ok": True,
        "error": "",
        "results": top_df,
        "all_ranked": ranked,
        "method": ranking_method.lower(),
        "user_vector": u,
    }


def compare_ranking_methods(
    catalog_df: pd.DataFrame,
    user_vector: Sequence[float],
    top_n: int = 10,
) -> Dict[str, object]:
    """Compare Cosine Similarity ranking vs Euclidean Distance ranking side by side."""
    cos_res = compute_recommendations(catalog_df, user_vector, top_n=top_n, ranking_method="cosine")
    if not cos_res["ok"]:
        return cos_res
    all_df = cos_res["all_ranked"].copy()
    all_df["rank_difference"] = all_df["euclidean_rank"] - all_df["cosine_rank"]
    cosine_top = all_df.sort_values("cosine_rank").head(top_n).reset_index(drop=True)
    euclidean_top = all_df.sort_values("euclidean_rank").head(top_n).reset_index(drop=True)
    overlap = len(set(cosine_top["id"]).intersection(set(euclidean_top["id"])))
    return {
        "ok": True,
        "error": "",
        "cosine_top": cosine_top,
        "euclidean_top": euclidean_top,
        "all_compared": all_df,
        "overlap_count": overlap,
        "top_n": min(top_n, len(all_df)),
    }
