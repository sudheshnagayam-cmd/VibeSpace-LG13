"""VibeSpace — Movie/Song Vibe Recommender (Group LG 13).

Entry point for the Streamlit web application.
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=False)

st.set_page_config(
    page_title="VibeSpace · Movie/Song Vibe Recommender",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.navigation import init_session_state, render_sidebar
from components.theme import inject_theme, render_footer
from utils.data_loader import load_cached_datasets
from views.about import render_about
from views.dataset_explorer import render_dataset_explorer
from views.discover import render_discover
from views.favorites import render_favorites
from views.home import render_home
from views.math_lab import render_math_lab


def main() -> None:
    inject_theme()
    init_session_state()
    selected_page = render_sidebar()

    bundle = load_cached_datasets()
    movies_df = bundle["movies"]
    songs_df = bundle["songs"]

    if bundle["errors"]:
        st.error("Dataset validation encountered issues:")
        for err in bundle["errors"]:
            st.write(f"- {err}")
        st.stop()

    if selected_page == "Home":
        render_home(movies_df, songs_df)
    elif selected_page == "Discover":
        render_discover(movies_df, songs_df)
    elif selected_page == "Math Lab":
        render_math_lab(movies_df, songs_df)
    elif selected_page == "Dataset Explorer":
        render_dataset_explorer(movies_df, songs_df)
    elif selected_page == "My Favorites":
        render_favorites()
    elif selected_page == "About Project":
        render_about()
    else:
        render_home(movies_df, songs_df)

    render_footer()


if __name__ == "__main__":
    main()
