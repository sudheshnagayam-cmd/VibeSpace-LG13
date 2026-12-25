"""Sidebar navigation and session-state helpers for VibeSpace."""

from __future__ import annotations

import streamlit as st

from components.theme import svg_data_uri
from services.itunes_service import clear_itunes_cache
from services.tmdb_service import clear_tmdb_cache, get_tmdb_status
from utils.math_utils import MOOD_PRESETS


PAGES = [
    ("Home", "🏠 Home"),
    ("Discover", "✨ Discover Vibe"),
    ("Math Lab", "📐 Math Lab"),
    ("Dataset Explorer", "🗂️ Dataset Explorer"),
    ("My Favorites", "💜 My Favorites"),
    ("About Project", "ℹ️ About Project"),
]

PAGE_KEYS = [p[0] for p in PAGES]
PAGE_LABELS = {k: lbl for k, lbl in PAGES}


def init_session_state() -> None:
    """Initialize all shared session state variables once."""

    defaults = {
        "active_page": "Home",
        "nav_radio": "Home",
        "mood_preset": "Happy",
        "happiness": float(MOOD_PRESETS["Happy"]["vector"][0]),
        "energy": float(MOOD_PRESETS["Happy"]["vector"][1]),
        "emotion": float(MOOD_PRESETS["Happy"]["vector"][2]),
        "relaxation": float(MOOD_PRESETS["Happy"]["vector"][3]),
        "category_filter": "Both Movies & Songs",
        "language_filter": ["All"],
        "genre_filter": ["All"],
        "top_n": 8,
        "ranking_method": "Cosine Similarity",
        "favorites": [],
        "has_searched": True,
        "fetch_artwork": True,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def navigate_to(page_key: str) -> None:
    """Switch active page safely before sidebar widgets instantiate."""

    if page_key in PAGE_KEYS:
        st.session_state["active_page"] = page_key
        st.session_state["pending_page"] = page_key
        st.rerun()


def apply_mood_preset(preset_name: str) -> None:
    """Update the four mood slider values to a named preset."""

    if preset_name in MOOD_PRESETS:
        vec = MOOD_PRESETS[preset_name]["vector"]

        st.session_state["mood_preset"] = preset_name
        st.session_state["happiness"] = float(vec[0])
        st.session_state["energy"] = float(vec[1])
        st.session_state["emotion"] = float(vec[2])
        st.session_state["relaxation"] = float(vec[3])


def is_favorite(item_id: str) -> bool:
    """Check whether an item is already saved."""

    return any(
        f.get("id") == item_id
        for f in st.session_state.get("favorites", [])
    )


def toggle_favorite(item_dict: dict) -> str:
    """Add or remove an item from session-based favorites."""

    favs = st.session_state.setdefault("favorites", [])
    item_id = str(item_dict.get("id", ""))

    if not item_id:
        return "invalid"

    for idx, existing in enumerate(favs):
        if existing.get("id") == item_id:
            favs.pop(idx)
            return "removed"

    favs.append(dict(item_dict))
    return "added"


def render_sidebar() -> str:
    """Render branded sidebar navigation and API status summary."""

    with st.sidebar:

        # VibeSpace logo
        logo_uri = svg_data_uri("logo.svg")

        if logo_uri:
            st.markdown(
                f'<div style="padding:0.25rem 0 0.85rem 0;">'
                f'<img src="{logo_uri}" alt="VibeSpace Logo" '
                f'style="width:100%;max-width:215px;"/>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown("### VibeSpace")

        # Safe programmatic navigation
        pending = st.session_state.pop("pending_page", None)

        if pending in PAGE_KEYS:
            st.session_state["active_page"] = pending
            st.session_state["nav_radio"] = pending
        else:
            current_page = st.session_state.get("active_page", "Home")

            if "nav_radio" not in st.session_state:
                st.session_state["nav_radio"] = current_page

        selected = st.radio(
            "Navigation",
            options=PAGE_KEYS,
            format_func=lambda k: PAGE_LABELS[k],
            key="nav_radio",
            label_visibility="collapsed",
        )

        st.session_state["active_page"] = selected

        st.divider()

        # Active mood vector
        u = [
            st.session_state["happiness"],
            st.session_state["energy"],
            st.session_state["emotion"],
            st.session_state["relaxation"],
        ]

        st.markdown(
            f"""
            <div style="background:rgba(26,32,53,0.75);border:1px solid rgba(148,163,184,0.18);border-radius:12px;padding:0.72rem 0.85rem;margin-bottom:0.75rem;">
              <div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.06em;color:#94A3B8;font-weight:700;">Active Mood Vector U</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:0.9rem;color:#22D3EE;font-weight:600;margin-top:0.2rem;">
                [{u[0]:.1f}, {u[1]:.1f}, {u[2]:.1f}, {u[3]:.1f}]
              </div>
              <div style="font-size:0.75rem;color:#CBD5E1;margin-top:0.22rem;">
                Preset: {st.session_state.get('mood_preset', 'Custom Mood')}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Favorites counter
        fav_count = len(st.session_state.get("favorites", []))

        st.caption(f"💜 Saved Favorites (session): **{fav_count}**")

        # API status indicators
        tmdb_status = get_tmdb_status()

        if tmdb_status == "Connected":
            tmdb_icon = "🟢"
        elif tmdb_status == "Configured":
            tmdb_icon = "🟡"
        else:
            tmdb_icon = "⚪"

        st.markdown(
            f'<div style="font-size:0.75rem;color:#94A3B8;'
            f'line-height:1.65;margin-top:0.5rem;">'

            f'<div><strong>TMDB Posters:</strong> '
            f'{tmdb_icon} {tmdb_status}</div>'

            f'<div><strong>OMDb Posters:</strong> '
            f'🔵 Fallback provider</div>'

            f'<div><strong>iTunes Covers:</strong> '
            f'🟢 Active (no key required)</div>'

            f'<div style="margin-top:0.5rem;font-size:0.73rem;'
            f'color:#A78BFA;">Aurora University</div>'

            f'<div style="font-size:0.71rem;">'
            f'Group LG 13 · Linear Algebra</div>'

            f'</div>',
            unsafe_allow_html=True,
        )

        # Artwork retry button
        if st.button(
            "↻ Retry Artwork",
            key="sidebar_retry_art",
            use_container_width=True,
        ):
            clear_tmdb_cache()
            clear_itunes_cache()
            st.rerun()

    return selected