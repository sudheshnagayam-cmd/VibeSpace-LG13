"""Theme injection and base64 SVG asset utilities for VibeSpace."""

from __future__ import annotations

import base64
from pathlib import Path
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"


@st.cache_data(show_spinner=False)
def read_asset_text(relative_path: str) -> str:
    """Read a text asset file safely."""

    path = ASSETS_DIR / relative_path

    if path.exists():
        return path.read_text(encoding="utf-8")

    return ""


@st.cache_data(show_spinner=False)
def svg_data_uri(relative_path: str) -> str:
    """Convert a local SVG file to a base64 data URI."""

    raw = read_asset_text(relative_path)

    if not raw:
        return ""

    encoded = base64.b64encode(
        raw.encode("utf-8")
    ).decode("ascii")

    return f"data:image/svg+xml;base64,{encoded}"


def inject_theme() -> None:
    """Inject VibeSpace custom CSS into the current Streamlit page."""

    css = read_asset_text("styles.css")

    if css:
        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True,
        )


def render_footer() -> None:
    """Render academic project information and API attribution."""

    st.markdown(
        '<div class="vs-footer">'

        '<strong>VibeSpace</strong> · '
        'Movie/Song Vibe Recommender<br/>'

        'Aurora University · Group LG 13 · '
        'Mathematics — Linear Algebra Project<br/>'

        'Mood ratings are manually curated subjective '
        'educational values (0–10).<br/>'

        'Movie metadata and posters provided through '
        '<a href="https://www.themoviedb.org/" '
        'target="_blank" rel="noopener noreferrer">TMDB</a> '
        'and '
        '<a href="https://www.omdbapi.com/" '
        'target="_blank" rel="noopener noreferrer">OMDb</a>. '
        'Song album artwork and store links provided '
        'courtesy of the iTunes Search API.<br/>'

        'This product uses the TMDB API but is not '
        'endorsed or certified by TMDB.<br/>'

        'Developed for non-commercial academic and educational purposes.'

        '</div>',
        unsafe_allow_html=True,
    )