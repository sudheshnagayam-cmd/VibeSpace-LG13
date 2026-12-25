"""Interactive Dataset Explorer page for VibeSpace."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.math_utils import AMBIENT_DIMENSION, FEATURE_COLUMNS, FEATURE_LABELS, matrix_rank
from utils.visualization_utils import category_count_chart, mood_distribution_chart


def _prepare_export_df(df: pd.DataFrame, category: str) -> pd.DataFrame:
    """Export only curated local columns (no third-party API payloads)."""
    if category == "movie":
        cols = [
            "id", "title", "release_year", "language", "genre",
            "description", "happiness", "energy", "emotion", "relaxation",
        ]
    else:
        cols = [
            "id", "title", "artist", "album", "release_year", "language", "genre",
            "description", "happiness", "energy", "emotion", "relaxation",
        ]
    return df[[c for c in cols if c in df.columns]].copy()


def render_dataset_explorer(movies_df: pd.DataFrame, songs_df: pd.DataFrame) -> None:
    """Render browsable, filterable dataset views with stats and CSV downloads."""
    st.markdown("## 🗂️ Dataset Explorer")
    st.markdown(
        '<div class="vs-note">📚 <strong>Educational Data Notice:</strong> All mood scores (0–10) are manually curated, subjective educational ratings — not scientifically measured traits or values retrieved from TMDB/iTunes APIs.</div>',
        unsafe_allow_html=True,
    )

    tab_m, tab_s = st.tabs([f"🎬 Movies ({len(movies_df)})", f"🎵 Songs ({len(songs_df)})"])

    for tab, df, cat in [(tab_m, movies_df, "movie"), (tab_s, songs_df, "song")]:
        with tab:
            mat = df[FEATURE_COLUMNS].astype(float).to_numpy()
            rk = matrix_rank(mat)

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Items (Rows)", len(df))
            s2.metric("Matrix Shape", f"{mat.shape[0]} × {mat.shape[1]}")
            s3.metric("Matrix Rank", f"{rk} / {AMBIENT_DIMENSION}")
            s4.metric("Languages", df["language"].nunique())

            # Filters
            fc1, fc2, fc3, fc4 = st.columns([1.4, 1, 1, 1])
            with fc1:
                search = st.text_input(
                    "Search by title or artist" if cat == "song" else "Search by title",
                    key=f"exp_search_{cat}",
                )
            with fc2:
                langs = st.multiselect(
                    "Language",
                    options=sorted(df["language"].unique()),
                    key=f"exp_lang_{cat}",
                )
            with fc3:
                genres = st.multiselect(
                    "Genre",
                    options=sorted(df["genre"].unique()),
                    key=f"exp_genre_{cat}",
                )
            with fc4:
                sort_by = st.selectbox(
                    "Sort by",
                    options=["id", "title", "release_year"] + FEATURE_COLUMNS,
                    key=f"exp_sort_{cat}",
                )

            with st.expander("🎚️ Filter by mood rating ranges"):
                mc1, mc2, mc3, mc4 = st.columns(4)
                h_rng = mc1.slider("Happiness", 0.0, 10.0, (0.0, 10.0), 0.5, key=f"exp_h_{cat}")
                en_rng = mc2.slider("Energy", 0.0, 10.0, (0.0, 10.0), 0.5, key=f"exp_en_{cat}")
                em_rng = mc3.slider("Emotion", 0.0, 10.0, (0.0, 10.0), 0.5, key=f"exp_em_{cat}")
                rx_rng = mc4.slider("Relaxation", 0.0, 10.0, (0.0, 10.0), 0.5, key=f"exp_rx_{cat}")

            filtered = df.copy()
            if search.strip():
                q = search.strip().lower()
                mask = filtered["title"].str.lower().str.contains(q, na=False)
                if cat == "song":
                    mask = mask | filtered["artist"].str.lower().str.contains(q, na=False)
                filtered = filtered[mask]
            if langs:
                filtered = filtered[filtered["language"].isin(langs)]
            if genres:
                filtered = filtered[filtered["genre"].isin(genres)]
            filtered = filtered[
                filtered["happiness"].between(h_rng[0], h_rng[1])
                & filtered["energy"].between(en_rng[0], en_rng[1])
                & filtered["emotion"].between(em_rng[0], em_rng[1])
                & filtered["relaxation"].between(rx_rng[0], rx_rng[1])
            ]
            ascending = sort_by in {"id", "title"}
            filtered = filtered.sort_values(sort_by, ascending=ascending).reset_index(drop=True)

            # Display table with vector column
            display_df = filtered.copy()
            display_df["vector"] = display_df.apply(
                lambda r: f"[{r['happiness']:.1f}, {r['energy']:.1f}, {r['emotion']:.1f}, {r['relaxation']:.1f}]",
                axis=1,
            )
            cols_show = (
                ["id", "title", "release_year", "language", "genre", "vector"]
                + FEATURE_COLUMNS
                if cat == "movie"
                else ["id", "title", "artist", "album", "release_year", "language", "genre", "vector"]
                + FEATURE_COLUMNS
            )
            st.dataframe(display_df[cols_show], use_container_width=True, hide_index=True, height=340)

            export_csv = _prepare_export_df(filtered, cat).to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"⬇️ Download Filtered {cat.title()}s CSV ({len(filtered)} rows)",
                data=export_csv,
                file_name=f"vibespace_{cat}s_educational.csv",
                mime="text/csv",
                key=f"exp_dl_{cat}",
            )

            if not filtered.empty:
                st.markdown("#### Summary Statistics")
                stats_df = filtered[FEATURE_COLUMNS].describe().T[["mean", "std", "min", "50%", "max"]]
                stats_df.index = FEATURE_LABELS
                stats_df.columns = ["Mean", "Std Dev", "Min", "Median", "Max"]
                st.dataframe(stats_df.round(2), use_container_width=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(
                        mood_distribution_chart(filtered, title=f"{cat.title()} Mood Distributions"),
                        use_container_width=True,
                    )
                with c2:
                    st.plotly_chart(
                        category_count_chart(filtered, "language", title=f"{cat.title()}s by Language"),
                        use_container_width=True,
                    )
                st.plotly_chart(
                    category_count_chart(filtered, "genre", title=f"{cat.title()}s by Genre", height=290),
                    use_container_width=True,
                )
