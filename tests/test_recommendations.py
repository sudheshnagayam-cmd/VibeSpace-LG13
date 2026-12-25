"""Automated tests for the recommendation engine, filters, and favorites."""

import numpy as np

from components.navigation import toggle_favorite
from services.recommendation_service import (
    compare_ranking_methods,
    compute_recommendations,
    filter_catalog,
)
from utils.data_loader import load_all_datasets


def test_recommendations_sorted_correctly():
    bundle = load_all_datasets()
    catalog = filter_catalog(bundle["movies"], bundle["songs"], category_mode="Both")
    res = compute_recommendations(catalog, [9.5, 9.5, 3.0, 2.0], top_n=10, ranking_method="cosine")
    assert res["ok"] is True
    scores = res["results"]["cosine_similarity"].to_numpy()
    assert np.all(scores[:-1] >= scores[1:])
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_different_moods_produce_different_top_matches():
    bundle = load_all_datasets()
    catalog = filter_catalog(bundle["movies"], bundle["songs"], category_mode="Songs")
    party = compute_recommendations(catalog, [9.6, 9.8, 3.0, 1.8], top_n=5)
    sad = compute_recommendations(catalog, [2.0, 3.0, 9.8, 6.5], top_n=5)
    assert party["ok"] and sad["ok"]
    assert party["results"]["id"].iloc[0] != sad["results"]["id"].iloc[0]


def test_language_and_genre_filters():
    bundle = load_all_datasets()
    telugu = filter_catalog(
        bundle["movies"],
        bundle["songs"],
        category_mode="Movies Only",
        languages=["Telugu"],
    )
    assert not telugu.empty
    assert set(telugu["category"]) == {"movie"}
    assert set(telugu["language"]) == {"Telugu"}

    empty = filter_catalog(
        bundle["movies"],
        bundle["songs"],
        category_mode="Movies Only",
        languages=["Telugu"],
        genres=["NonexistentGenreXYZ"],
    )
    assert empty.empty
    rec = compute_recommendations(empty, [7, 7, 7, 7])
    assert rec["ok"] is False


def test_zero_user_vector_handled_gracefully():
    bundle = load_all_datasets()
    catalog = filter_catalog(bundle["movies"], bundle["songs"])
    rec = compute_recommendations(catalog, [0.0, 0.0, 0.0, 0.0])
    assert rec["ok"] is False
    assert "zero" in rec["error"].lower()


def test_cosine_vs_euclidean_comparison():
    bundle = load_all_datasets()
    catalog = filter_catalog(bundle["movies"], bundle["songs"], category_mode="Movies")
    comp = compare_ranking_methods(catalog, [8.0, 4.0, 9.0, 8.0], top_n=8)
    assert comp["ok"] is True
    assert len(comp["cosine_top"]) == 8
    assert len(comp["euclidean_top"]) == 8
    assert "rank_difference" in comp["all_compared"].columns


def test_favorites_do_not_duplicate(monkeypatch):
    import streamlit as st

    fake_state = {"favorites": []}
    monkeypatch.setattr(st, "session_state", fake_state)
    item = {"id": "M001", "title": "RRR", "category": "movie"}
    assert toggle_favorite(item) == "added"
    assert len(fake_state["favorites"]) == 1
    assert toggle_favorite(item) == "removed"
    assert len(fake_state["favorites"]) == 0
