"""My Favorites page (session-based, no account required)."""

from __future__ import annotations

import numpy as np
import streamlit as st

from components.cards import render_item_card
from components.navigation import navigate_to
from utils.math_utils import FEATURE_COLUMNS


def render_favorites() -> None:
    """Display saved session favorites with filtering and summary stats."""
    st.markdown("## 💜 My Favorites")
    st.markdown(
        '<div class="vs-note">ℹ️ Favorites are stored in <strong>Streamlit session state</strong> — no account or database is required. Saved items may reset when a new browser session starts.</div>',
        unsafe_allow_html=True,
    )

    favs = st.session_state.get("favorites", [])
    if not favs:
        st.info("You haven't saved any movies or songs yet. Head to Discover to explore recommendations and tap **💜 Favorite**.")
        if st.button("✨ Discover Recommendations", type="primary"):
            navigate_to("Discover")
        return

    movies_count = sum(1 for f in favs if f.get("category") == "movie")
    songs_count = sum(1 for f in favs if f.get("category") == "song")
    mat = np.array([[float(f.get(c, 0.0)) for c in FEATURE_COLUMNS] for f in favs], dtype=np.float64)
    avg_vec = np.mean(mat, axis=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Saved", len(favs))
    m2.metric("Movies", movies_count)
    m3.metric("Songs", songs_count)
    m4.metric("Avg Mood Vector", f"[{avg_vec[0]:.1f}, {avg_vec[1]:.1f}, {avg_vec[2]:.1f}, {avg_vec[3]:.1f}]")

    c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
    with c1:
        cat_filter = st.radio(
            "Filter saved items",
            options=["All", "Movies", "Songs"],
            horizontal=True,
        )
    with c2:
        if st.button("✨ Generate New Recommendations", use_container_width=True):
            navigate_to("Discover")
    with c3:
        if st.button("🗑️ Clear All Favorites", use_container_width=True):
            st.session_state["favorites"] = []
            st.rerun()

    filtered = favs
    if cat_filter == "Movies":
        filtered = [f for f in favs if f.get("category") == "movie"]
    elif cat_filter == "Songs":
        filtered = [f for f in favs if f.get("category") == "song"]

    if not filtered:
        st.warning(f"No {cat_filter.lower()} saved in your favorites yet.")
        return

    fetch_art = st.session_state.get("fetch_artwork", True)
    cols_per_row = 4
    for start in range(0, len(filtered), cols_per_row):
        row_items = filtered[start : start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for col, item in zip(cols, row_items):
            with col:
                render_item_card(
                    item,
                    key_prefix="fav_page",
                    match_percent=float(item["match_percent"]) if "match_percent" in item else None,
                    fetch_live_art=fetch_art,
                    show_details_expander=True,
                )
