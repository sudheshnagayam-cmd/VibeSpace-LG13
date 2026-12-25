"""Discover / Vibe Recommender page for VibeSpace."""

from __future__ import annotations

import random
import pandas as pd
import streamlit as st

from components.cards import render_item_card
from components.navigation import apply_mood_preset
from services.recommendation_service import (
    compare_ranking_methods,
    compute_recommendations,
    filter_catalog,
)
from utils.math_utils import (
    FEATURE_LABELS,
    MOOD_PRESETS,
    create_vector,
    is_zero_vector,
    normalize_vector,
    vector_magnitude,
)
from utils.visualization_utils import (
    bar_chart_vector,
    radar_chart_single,
    ranking_comparison_chart,
    similarity_bar_chart,
)


def _sync_preset_from_sliders(key: str) -> None:
    st.session_state[key] = st.session_state[f"_disc_{key}"]
    st.session_state["mood_preset"] = "Custom Mood"


def _surprise_me_callback() -> None:
    nonzero_presets = [p for p in MOOD_PRESETS.keys() if p != "Custom Mood"]
    apply_mood_preset(random.choice(nonzero_presets))
    st.session_state["has_searched"] = True


def _reset_mood_callback() -> None:
    apply_mood_preset("Happy")


def _reset_filters_callback() -> None:
    st.session_state["category_filter"] = "Both Movies & Songs"
    st.session_state["language_filter"] = ["All"]
    st.session_state["genre_filter"] = ["All"]
    st.session_state["top_n"] = 8
    st.session_state["ranking_method"] = "Cosine Similarity"


def render_discover(movies_df: pd.DataFrame, songs_df: pd.DataFrame) -> None:
    """Render the interactive mood selector and recommendation results page."""
    st.markdown("## ✨ Discover Your Vibe")
    st.caption(
        "Tune your 4D mood vector **U = [Happiness, Energy, Emotion, Relaxation]**. "
        "Ratings are subjective, manually curated educational values (0–10)."
    )

    # Mood preset selector buttons
    st.markdown("#### 1. Choose a Mood Preset")
    preset_names = list(MOOD_PRESETS.keys())
    p_cols_1 = st.columns(5)
    p_cols_2 = st.columns(5)
    for idx, name in enumerate(preset_names):
        col = p_cols_1[idx] if idx < 5 else p_cols_2[idx - 5]
        meta = MOOD_PRESETS[name]
        is_active = st.session_state.get("mood_preset") == name
        label = f"{meta['emoji']} {name}"
        with col:
            if st.button(
                label,
                key=f"disc_preset_{name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                apply_mood_preset(name)
                st.rerun()

    active_preset = st.session_state.get("mood_preset", "Custom Mood")
    if active_preset in MOOD_PRESETS:
        st.caption(f"**{active_preset}:** {MOOD_PRESETS[active_preset]['description']} (4D preset approximation)")

    # Sliders + live mood visualization
    ctrl_col, viz_col = st.columns([1.08, 1.0], gap="large")

    with ctrl_col:
        for key in ("happiness", "energy", "emotion", "relaxation"):
            st.session_state[f"_disc_{key}"] = float(st.session_state[key])

        st.markdown("#### 2. Fine-Tune Mood Sliders (0–10)")
        h = st.slider(
            "😄 Happiness",
            min_value=0.0,
            max_value=10.0,
            step=0.5,
            key="_disc_happiness",
            on_change=_sync_preset_from_sliders,
            args=("happiness",),
        )
        en = st.slider(
            "⚡ Energy",
            min_value=0.0,
            max_value=10.0,
            step=0.5,
            key="_disc_energy",
            on_change=_sync_preset_from_sliders,
            args=("energy",),
        )
        em = st.slider(
            "💖 Emotion",
            min_value=0.0,
            max_value=10.0,
            step=0.5,
            key="_disc_emotion",
            on_change=_sync_preset_from_sliders,
            args=("emotion",),
        )
        rx = st.slider(
            "🌿 Relaxation",
            min_value=0.0,
            max_value=10.0,
            step=0.5,
            key="_disc_relaxation",
            on_change=_sync_preset_from_sliders,
            args=("relaxation",),
        )

        # Action buttons (callbacks run before widgets instantiate — avoids session state errors)
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("🎯 Find Vibe", type="primary", use_container_width=True):
                st.session_state["has_searched"] = True
        with b2:
            st.button(
                "🎲 Surprise Me",
                use_container_width=True,
                on_click=_surprise_me_callback,
            )
        with b3:
            st.button(
                "↺ Reset Mood",
                use_container_width=True,
                on_click=_reset_mood_callback,
            )
        with b4:
            st.button(
                "🧹 Reset Filters",
                use_container_width=True,
                on_click=_reset_filters_callback,
            )

        # Filters
        st.markdown("#### 3. Catalog Filters")
        all_languages = sorted(set(movies_df["language"]).union(set(songs_df["language"])))
        all_genres = sorted(set(movies_df["genre"]).union(set(songs_df["genre"])))

        f1, f2 = st.columns(2)
        with f1:
            category_mode = st.selectbox(
                "Category",
                options=["Both Movies & Songs", "Movies Only", "Songs Only"],
                key="category_filter",
            )
            ranking_choice = st.selectbox(
                "Ranking Method",
                options=["Cosine Similarity", "Euclidean Distance"],
                key="ranking_method",
                help="Cosine similarity measures direction (angle θ); Euclidean distance measures straight-line gap.",
            )
        with f2:
            lang_sel = st.multiselect(
                "Preferred Language",
                options=["All"] + all_languages,
                key="language_filter",
            )
            top_n = st.slider(
                "Number of Recommendations",
                min_value=3,
                max_value=20,
                key="top_n",
            )

        g1, g2 = st.columns([1.4, 1.0])
        with g1:
            genre_sel = st.multiselect(
                "Preferred Genre",
                options=["All"] + all_genres,
                key="genre_filter",
            )
        with g2:
            st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
            fetch_art = st.toggle(
                "Fetch Live API Artwork",
                key="fetch_artwork",
                help="Loads TMDB posters & iTunes album covers lazily for displayed cards only.",
            )

    user_vec = create_vector(h, en, em, rx)
    mag = vector_magnitude(user_vec)

    with viz_col:
        st.markdown("#### Live Mood Vector Profile")
        m1, m2 = st.columns(2)
        m1.metric("Vector Magnitude ‖U‖", f"{mag:.3f}")
        if not is_zero_vector(user_vec):
            unit_u = normalize_vector(user_vec)
            m2.metric("Unit Vector Length", f"{vector_magnitude(unit_u):.3f}")
            st.code(
                f"U      = [{user_vec[0]:.1f}, {user_vec[1]:.1f}, {user_vec[2]:.1f}, {user_vec[3]:.1f}]\n"
                f"U_norm = [{unit_u[0]:.3f}, {unit_u[1]:.3f}, {unit_u[2]:.3f}, {unit_u[3]:.3f}]",
                language="text",
            )
        else:
            m2.metric("Unit Vector Length", "Undefined")
            st.code("U = [0.0, 0.0, 0.0, 0.0]  (Zero vector cannot be normalized)", language="text")

        tab_radar, tab_bar = st.tabs(["🕸️ Radar Chart", "📊 Bar Chart"])
        with tab_radar:
            st.plotly_chart(radar_chart_single(user_vec, label="Your Vibe"), use_container_width=True)
        with tab_bar:
            st.plotly_chart(bar_chart_vector(user_vec, title="Your Mood Scalars"), use_container_width=True)

    st.divider()

    # Compute mathematical recommendations
    filtered_df = filter_catalog(
        movies_df,
        songs_df,
        category_mode=category_mode,
        languages=lang_sel,
        genres=genre_sel,
    )
    method_key = "euclidean" if ranking_choice == "Euclidean Distance" else "cosine"
    rec = compute_recommendations(filtered_df, user_vec, top_n=top_n, ranking_method=method_key)

    if not rec["ok"]:
        st.warning(rec["error"])
        return

    results_df: pd.DataFrame = rec["results"]
    header_suffix = "Cosine Similarity" if method_key == "cosine" else "Euclidean Distance"
    st.markdown(f"### 🏆 Top {len(results_df)} Matches ({header_suffix})")
    st.caption(
        f"Evaluated **{len(rec['all_ranked'])}** items simultaneously using vectorized NumPy operations. "
        "Percentages represent **Vibe Match (cosine similarity × 100)**, not probability or guaranteed satisfaction."
    )

    if method_key == "euclidean":
        st.info(
            "Showing results sorted by **smallest Euclidean distance** ‖U − V‖. "
            "Notice that Euclidean ranking rewards similar vector magnitudes, whereas Cosine Similarity focuses purely on mood direction."
        )

    # Render responsive 4-column card grid
    cols_per_row = 4
    records = results_df.to_dict("records")
    for start in range(0, len(records), cols_per_row):
        row_items = records[start : start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for col, item in zip(cols, row_items):
            with col:
                render_item_card(
                    item,
                    key_prefix=f"disc_{method_key}",
                    rank=int(item["rank"]),
                    match_percent=float(item["match_percent"]),
                    match_reason=str(item["match_reason"]),
                    fetch_live_art=fetch_art,
                    show_details_expander=True,
                    euclidean_distance=float(item["euclidean_distance"]),
                )

    # Visual analytics and Cosine vs Euclidean comparison
    st.divider()
    st.markdown("### 📈 Similarity Analytics & Method Comparison")
    comp = compare_ranking_methods(filtered_df, user_vec, top_n=min(10, len(filtered_df)))

    chart_tab1, chart_tab2, chart_tab3 = st.tabs(
        ["📊 Similarity Scores", "⚖️ Cosine vs Euclidean", "📋 Side-by-Side Table"]
    )
    with chart_tab1:
        st.plotly_chart(similarity_bar_chart(results_df), use_container_width=True)
    with chart_tab2:
        st.markdown(
            f"""
            <div class="vs-note">
              <strong>Cosine Similarity vs Euclidean Distance:</strong>
              Cosine measures the <em>angle</em> between U and V — scaling a vector by 2 leaves similarity unchanged (e.g., [4, 2, 0, 2] and [8, 4, 0, 4] both give 100% match).
              Euclidean distance measures the <em>straight-line gap</em> ‖U − V‖, so magnitude differences penalize the score.
              In the top {comp['top_n']} items, <strong>{comp['overlap_count']}</strong> appear in both rankings.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            ranking_comparison_chart(comp["all_compared"], top_n=comp["top_n"]),
            use_container_width=True,
        )
    with chart_tab3:
        table_df = comp["all_compared"].sort_values("cosine_rank").head(comp["top_n"])[
            [
                "cosine_rank",
                "euclidean_rank",
                "rank_difference",
                "title",
                "category",
                "language",
                "match_percent",
                "euclidean_distance",
            ]
        ].copy()
        table_df.columns = [
            "Cosine Rank",
            "Euclidean Rank",
            "Rank Diff (E-C)",
            "Title",
            "Category",
            "Language",
            "Vibe Match (%)",
            "Euclidean Dist",
        ]
        table_df["Vibe Match (%)"] = table_df["Vibe Match (%)"].round(2)
        table_df["Euclidean Dist"] = table_df["Euclidean Dist"].round(3)
        st.dataframe(table_df, use_container_width=True, hide_index=True)
