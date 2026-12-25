"""Home landing page for VibeSpace."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.cards import render_item_card
from components.navigation import apply_mood_preset, navigate_to
from components.theme import svg_data_uri
from utils.math_utils import AMBIENT_DIMENSION, MOOD_PRESETS


def render_home(movies_df: pd.DataFrame, songs_df: pd.DataFrame) -> None:
    """Render the cinematic VibeSpace landing page."""
    hero_svg_uri = svg_data_uri("additional_original_assets/hero_vectors.svg")

    hero_left, hero_right = st.columns([1.45, 1.0], gap="large")
    with hero_left:
        st.markdown(
            """
            <div class="vs-hero">
              <div class="vs-hero-badge">✦ Group LG 13 · Linear Algebra Project</div>
              <h1 class="vs-hero-title">Find Your Next Vibe</h1>
              <p class="vs-hero-subtitle">
                Discover Telugu, Hindi, Tamil, and English movies &amp; songs powered by
                <strong>vectors, matrix operations, and cosine similarity in ℝ⁴</strong> —
                no black-box AI, just transparent mathematics.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if st.button("✨ Discover Your Vibe", type="primary", use_container_width=True):
                st.session_state["category_filter"] = "Both Movies & Songs"
                navigate_to("Discover")
        with c2:
            if st.button("🎬 Movies", use_container_width=True):
                st.session_state["category_filter"] = "Movies Only"
                navigate_to("Discover")
        with c3:
            if st.button("🎵 Songs", use_container_width=True):
                st.session_state["category_filter"] = "Songs Only"
                navigate_to("Discover")
        with c4:
            if st.button("📐 Math Lab", use_container_width=True):
                navigate_to("Math Lab")

    with hero_right:
        if hero_svg_uri:
            st.markdown(
                f'<div style="display:flex;align-items:center;height:100%;padding-top:0.5rem;">'
                f'<img src="{hero_svg_uri}" alt="Vector Space Diagram" style="width:100%;border-radius:18px;box-shadow:0 16px 40px rgba(0,0,0,0.4);"/>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Live Catalog Statistics
    st.markdown('<div class="vs-section-title">📊 Catalog Snapshot</div>', unsafe_allow_html=True)
    num_movies = len(movies_df)
    num_songs = len(songs_df)
    languages = sorted(set(movies_df["language"]).union(set(songs_df["language"])))
    stats = [
        (str(num_movies), "Curated Movies"),
        (str(num_songs), "Curated Songs"),
        (str(len(languages)), "Languages"),
        (f"ℝ^{AMBIENT_DIMENSION}", "Mood Feature Space"),
    ]
    scols = st.columns(4)
    for col, (val, lbl) in zip(scols, stats):
        with col:
            st.markdown(
                f'<div class="vs-stat-card"><div class="vs-stat-value">{val}</div><div class="vs-stat-label">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

    # Interactive Mood Category Cards
    st.markdown('<div class="vs-section-title">🎭 Pick a Mood to Jump In</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="vs-section-sub">Each mood preset maps to a curated 4D vector [Happiness, Energy, Emotion, Relaxation].</p>',
        unsafe_allow_html=True,
    )
    showcase_moods = ["Happy", "Sad / Emotional", "Energetic", "Romantic", "Relaxed", "Motivated", "Nostalgic", "Party"]
    row1 = st.columns(4)
    row2 = st.columns(4)
    for idx, name in enumerate(showcase_moods):
        col = row1[idx] if idx < 4 else row2[idx - 4]
        meta = MOOD_PRESETS[name]
        vec = meta["vector"]
        with col:
            st.markdown(
                f"""
                <div class="vs-card" style="padding:0.9rem 1rem; border-top:3px solid {meta['color']}; margin-bottom:0.4rem;">
                  <div style="font-size:1.35rem;">{meta['emoji']}</div>
                  <div style="font-weight:700; color:#F8FAFC; margin-top:0.2rem;">{name}</div>
                  <div style="font-size:0.78rem; color:#94A3B8; margin:0.15rem 0 0.3rem 0;">{meta['description']}</div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.76rem; color:{meta['color']};">
                    [{vec[0]:.1f}, {vec[1]:.1f}, {vec[2]:.1f}, {vec[3]:.1f}]
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Try {name}", key=f"home_mood_{idx}", use_container_width=True):
                apply_mood_preset(name)
                st.session_state["category_filter"] = "Both Movies & Songs"
                navigate_to("Discover")

    # How it works strip
    st.markdown('<div class="vs-section-title">⚙️ How VibeSpace Recommends</div>', unsafe_allow_html=True)
    steps = [
        ("1", "Select Mood", "Choose a preset or tune four sliders from 0 to 10."),
        ("2", "Build Vector U", "Form your 4D preference vector in NumPy."),
        ("3", "Normalize Matrix", "Scale all catalog rows and U to unit length."),
        ("4", "Cosine Similarity", "Multiply M_norm @ U_norm for all scores at once."),
        ("5", "Rank & Display", "Sort top matches and lazily fetch TMDB/iTunes art."),
    ]
    wcols = st.columns(5)
    for col, (num, title, desc) in zip(wcols, steps):
        with col:
            st.markdown(
                f"""
                <div class="vs-step-card">
                  <div class="vs-step-num">{num}</div>
                  <div style="font-weight:700; font-size:0.92rem; color:#F8FAFC;">{title}</div>
                  <div style="font-size:0.78rem; color:#94A3B8; margin-top:0.25rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Syllabus concepts overview
    st.markdown('<div class="vs-section-title">📐 Linear Algebra Concepts Inside</div>', unsafe_allow_html=True)
    concepts = [
        ("Scalars", "Individual 0–10 mood ratings & scaling factors"),
        ("Vectors", "4D user & item vibe representations in ℝ⁴"),
        ("NumPy Arrays", "1D vectors & N×4 matrices with float64 precision"),
        ("Linear Independence", "Rank checks on user-selected catalog subsets"),
        ("Basis", "Standard ℝ⁴ basis e₁…e₄ & row-space basis"),
        ("Dimension", "Ambient dim(ℝ⁴) = 4 vs dataset matrix rank"),
        ("Matrix Operations", "Transpose, M @ u dot products & heatmaps"),
        ("Determinants", "4×4 square matrix invertibility & singularity"),
    ]
    ccols = st.columns(4)
    for idx, (topic, desc) in enumerate(concepts):
        with ccols[idx % 4]:
            st.markdown(
                f"""
                <div class="vs-card" style="padding:0.85rem 1rem; margin-bottom:0.6rem;">
                  <div style="font-weight:700; color:#DDD6FE; font-size:0.92rem;">{topic}</div>
                  <div style="font-size:0.79rem; color:#94A3B8; margin-top:0.2rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Featured Movies & Songs
    st.markdown('<div class="vs-section-title">🌟 Featured from the Catalog</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="vs-section-sub">A glimpse across Telugu, Hindi, Tamil, and English titles. Mood ratings are curated subjective educational values.</p>',
        unsafe_allow_html=True,
    )
    feat_movies = movies_df[movies_df["id"].isin(["M001", "M040"])].to_dict("records")
    feat_songs = songs_df[songs_df["id"].isin(["S014", "S040"])].to_dict("records")
    featured = feat_movies + feat_songs
    if featured:
        fcols = st.columns(len(featured))
        fetch_art = st.session_state.get("fetch_artwork", True)
        for col, item in zip(fcols, featured):
            with col:
                render_item_card(
                    item,
                    key_prefix="home_feat",
                    fetch_live_art=fetch_art,
                    show_details_expander=False,
                )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    cta1, cta2 = st.columns([2, 1])
    with cta1:
        st.markdown(
            '<div class="vs-note">🎓 <strong>Academic Demo:</strong> Open the interactive Math Lab to inspect live NumPy calculations, matrix ranks, determinants, and step-by-step cosine similarity on real dataset vectors.</div>',
            unsafe_allow_html=True,
        )
    with cta2:
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        if st.button("Open Interactive Math Lab →", type="primary", use_container_width=True):
            navigate_to("Math Lab")
