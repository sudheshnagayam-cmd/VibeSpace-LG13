"""Academic About Project page for VibeSpace (Group LG 13)."""

from __future__ import annotations

import streamlit as st


def render_about() -> None:
    """Render academic project documentation and API attribution."""

    st.markdown("## ℹ️ About VibeSpace")

    st.caption(
        "Aurora University · Mathematics — Linear Algebra · "
        "**Group LG 13**"
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="vs-card">
              <div style="font-size:0.78rem;color:#22D3EE;font-weight:700;text-transform:uppercase;">Project Title</div>
              <div style="font-size:1.1rem;font-weight:800;color:#F8FAFC;margin-top:0.2rem;">Movie/Song Vibe Recommender</div>
              <div style="font-size:0.84rem;color:#94A3B8;margin-top:0.25rem;">Brand: VibeSpace</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="vs-card">
              <div style="font-size:0.78rem;color:#A78BFA;font-weight:700;text-transform:uppercase;">Academic Group</div>
              <div style="font-size:1.1rem;font-weight:800;color:#F8FAFC;margin-top:0.2rem;">Group LG 13</div>
              <div style="font-size:0.84rem;color:#94A3B8;margin-top:0.25rem;">5 Team Members</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            """
            <div class="vs-card">
              <div style="font-size:0.78rem;color:#34D399;font-weight:700;text-transform:uppercase;">Subject</div>
              <div style="font-size:1.1rem;font-weight:800;color:#F8FAFC;margin-top:0.2rem;">Mathematics — Linear Algebra</div>
              <div style="font-size:0.84rem;color:#94A3B8;margin-top:0.25rem;">Aurora University</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Team members
    st.markdown("### 👥 Project Team — Group LG 13")

    members = [
        ("Jaswanth Kumar", "9026"),
        ("Sudeshna", "9039"),
        ("Jaydeep Mallick", "9047"),
        ("Bhargava Sai", "9055"),
        ("Rithwik Reddy", "9059"),
    ]

    team_cols = st.columns(5)

    for col, (name, roll_no) in zip(team_cols, members):
        with col:
            st.markdown(
                f'<div class="vs-card" style="text-align:center;">'
                f'<div style="font-size:1.8rem;">👤</div>'
                f'<div style="font-size:1rem;font-weight:700;color:#F8FAFC;">'
                f'{name}</div>'
                f'<div style="font-size:0.85rem;color:#22D3EE;margin-top:0.4rem;">'
                f'Roll No: {roll_no}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Objective
    st.markdown("### 🎯 Project Objective & Problem Statement")

    st.write(
        "Streaming platforms host thousands of movies and songs across "
        "multiple languages, making manual mood-based discovery slow. "
        "**VibeSpace** solves this using **classical linear algebra rather "
        "than black-box AI models**. By modeling user mood and every "
        "movie/song as a 4-dimensional vector in **ℝ⁴**, the engine "
        "computes similarity transparently using NumPy matrix operations."
    )

    # Workflow
    st.markdown("### 🔁 Recommendation Workflow")

    st.code(
        "User Mood Selection (Sliders / Preset)\n"
        "   │\n"
        "   ▼\n"
        "4D Numerical User Vector U ∈ ℝ⁴ "
        "[Happiness, Energy, Emotion, Relaxation]\n"
        "   │\n"
        "   ▼\n"
        "Curated Dataset Feature Matrix M (shape: N × 4)\n"
        "   │\n"
        "   ▼\n"
        "Row-wise Vector Normalization (M_norm, U_norm)\n"
        "   │\n"
        "   ▼\n"
        "Vectorized Matrix-Vector Product "
        "(scores = M_norm @ U_norm)\n"
        "   │\n"
        "   ▼\n"
        "Cosine Similarity Ranking & Top-N Selection\n"
        "   │\n"
        "   ▼\n"
        "External Artwork Retrieval\n"
        "   ├── Movies: TMDB → OMDb → SVG Fallback\n"
        "   └── Songs: iTunes Search API → SVG Fallback\n"
        "   │\n"
        "   ▼\n"
        "Interactive Visual Display & Math Lab Explanations",
        language="text",
    )

    # Architecture
    st.markdown("### 🏗️ System Architecture")

    st.code(
        "Movie-Song-Vibe-Recommender/\n"
        "├── app.py          # Entry point & page router\n"
        "├── data/           # Curated movie and song CSV datasets\n"
        "├── utils/          # NumPy math engine, validators and charts\n"
        "├── services/       # Recommendation, TMDB, OMDb and iTunes services\n"
        "├── components/     # Theme, sidebar navigation and item cards\n"
        "├── views/          # Home, Discover, Math Lab, Dataset Explorer,\n"
        "│                   # Favorites and About pages\n"
        "├── assets/         # Original SVG logo, fallback artwork and CSS\n"
        "└── tests/          # Automated pytest suite",
        language="text",
    )

    # Mathematical concepts
    st.markdown("### 📐 Mathematical Concepts & Technologies")

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown(
            """
            **Syllabus Topics Implemented**

            - Scalars & scalar multiplication
            - Vectors, magnitude, addition, subtraction & dot product
            - NumPy 1D/2D array representation (`float64`)
            - Linear independence via matrix rank
            - Standard basis of $\\mathbb{R}^4$ & row-space basis
            - Ambient dimension vs matrix rank
            - Matrix operations & vectorized `M @ u`
            - Determinants of square matrices ($2\\times 2$ & $4\\times 4$)
            - Supporting: Cosine similarity, Euclidean distance & normalization
            """
        )

    with col_r:
        st.markdown(
            """
            **Technology Stack**

            - **Python 3.11** — core programming language
            - **Streamlit** — interactive web UI & session state
            - **NumPy** — vectorized linear algebra engine
            - **Pandas** — CSV dataset management & filtering
            - **Plotly** — interactive charts and visualizations
            - **Requests & python-dotenv** — API integration and configuration
            - **Pytest** — automated mathematical & API tests
            - **TMDB API** — primary movie metadata provider
            - **OMDb API** — alternative movie poster provider
            - **iTunes Search API** — song album artwork and store links
            """
        )

    # Applications, limitations and future scope
    st.markdown("### 🌍 Real-World Applications, Limitations & Future Scope")

    a1, a2, a3 = st.columns(3)

    with a1:
        st.markdown(
            """
            <div class="vs-card">
              <strong style="color:#34D399;">Applications</strong>
              <ul style="font-size:0.84rem;color:#CBD5E1;padding-left:1.1rem;margin-top:0.4rem;">
                <li>Content-based movie & music recommendation</li>
                <li>Document & search relevance matching</li>
                <li>E-commerce product similarity</li>
                <li>Educational vector-space visualization</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with a2:
        st.markdown(
            """
            <div class="vs-card">
              <strong style="color:#FBBF24;">Limitations</strong>
              <ul style="font-size:0.84rem;color:#CBD5E1;padding-left:1.1rem;margin-top:0.4rem;">
                <li>Mood ratings are subjective educational estimates</li>
                <li>4D space simplifies complex human emotions</li>
                <li>Session-based favorites may reset on new sessions</li>
                <li>External artwork depends on API availability and internet connectivity</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with a3:
        st.markdown(
            """
            <div class="vs-card">
              <strong style="color:#22D3EE;">Future Improvements</strong>
              <ul style="font-size:0.84rem;color:#CBD5E1;padding-left:1.1rem;margin-top:0.4rem;">
                <li>Expand catalog across more languages & eras</li>
                <li>Add weighted feature sliders (user priorities)</li>
                <li>Optional user-saved JSON export/import of favorites</li>
                <li>Explore PCA / SVD dimensionality reduction demos</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # API Credits
    st.markdown("### ©️ API Credits & Attribution")

    st.markdown(
        '<div class="vs-note">'

        '<strong>TMDB Attribution:</strong> '
        'This product uses the TMDB API but is not endorsed or certified '
        'by TMDB. Movie metadata and posters are retrieved from '
        '<a href="https://www.themoviedb.org/" target="_blank" '
        'rel="noopener noreferrer">The Movie Database</a> '
        'when the API is configured and reachable.'

        '<br/><br/>'

        '<strong>OMDb Attribution:</strong> '
        'Movie metadata and poster URLs are retrieved using the '
        '<a href="https://www.omdbapi.com/" target="_blank" '
        'rel="noopener noreferrer">OMDb API</a> '
        'as an alternative when TMDB artwork is unavailable. '
        'Movie artwork belongs to its respective rights holders. '

        '<br/><br/>'

        '<strong>iTunes Attribution:</strong> '
        'Song album artwork and official store links are retrieved '
        'using the iTunes Search API. Album artwork is displayed '
        'without modification in its original square aspect ratio '
        'with official iTunes Store badge links.'

        '<br/><br/>'

        '<strong>Educational Data Notice:</strong> '
        'VibeSpace is a non-commercial academic project. All mood '
        'ratings are manually curated educational estimates. '
        'External API metadata is used only for display purposes '
        'and does not determine the mathematical recommendation scores. '
        'No copyrighted songs are downloaded or played by the application.'

        '<br/><br/>'

        '<strong>Legacy Spotify Note:</strong> '
        'The Spotify service module is retained for compatibility '
        'with earlier tests. The active song artwork provider is iTunes.'

        '</div>',
        unsafe_allow_html=True,
    )