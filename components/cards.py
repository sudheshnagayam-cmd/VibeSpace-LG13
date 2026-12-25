"""Reusable card rendering components for movies and songs."""

from __future__ import annotations

import html
from typing import Dict, Optional
import streamlit as st

from components.navigation import is_favorite, toggle_favorite
from components.theme import svg_data_uri
from services.itunes_service import ITUNES_BADGE_URL, fetch_itunes_metadata
from services.tmdb_service import fetch_movie_metadata
from services.omdb_service import fetch_omdb_metadata
from utils.math_utils import FEATURE_COLUMNS, FEATURE_LABELS, get_mood_tags


def _get_artwork(row: dict, fetch_live: bool) -> Dict[str, object]:
    """Fetch artwork lazily using success-only service caches (never caches failures permanently)."""
    cat = row.get("category", "movie")
    if not fetch_live:
        return {"source": "fallback", "poster_url": None, "album_art_url": None}

    if cat == "movie":
        tmdb_art = fetch_movie_metadata(
            title=str(row.get("title", "")),
            release_year=int(row.get("release_year", 0)),
            language=str(row.get("language", "")),
            tmdb_id=str(row.get("optional_tmdb_id", "")),
        )

        if tmdb_art.get("poster_url"):
            return tmdb_art

        omdb_art = fetch_omdb_metadata(
            title=str(row.get("title", "")),
            release_year=int(row.get("release_year", 0)),
        )

        if omdb_art.get("poster_url"):
            return omdb_art

        return {
            **tmdb_art,
            "status": (
                str(tmdb_art.get("status", "TMDB unavailable"))
                + "; "
                + str(omdb_art.get("status", "OMDb unavailable"))
            ),
        }

    return fetch_itunes_metadata(
        title=str(row.get("title", "")),
        artist=str(row.get("artist", "")),
        album=str(row.get("album", "")),
    )


def render_item_card(
    row: dict,
    key_prefix: str = "rec",
    rank: Optional[int] = None,
    match_percent: Optional[float] = None,
    match_reason: str = "",
    fetch_live_art: bool = True,
    show_details_expander: bool = True,
    euclidean_distance: Optional[float] = None,
) -> None:
    """Render a polished movie or song card without CommonMark code-block indentation bugs."""
    cat = str(row.get("category", "movie"))
    is_movie = cat == "movie"
    item_id = str(row.get("id", ""))

    title = html.escape(str(row.get("title", "Untitled")))
    year = int(row.get("release_year", 0))
    language = html.escape(str(row.get("language", "")))
    genre = html.escape(str(row.get("genre", "")))
    desc = html.escape(str(row.get("description", "")))
    artist = html.escape(str(row.get("artist", "")))
    album = html.escape(str(row.get("album", "")))

    art = _get_artwork(row, fetch_live=fetch_live_art)

    if is_movie:
        img_src = art.get("poster_url") or svg_data_uri("fallback_movie.svg")
        frame_class = "vs-artwork-frame-movie"
        cat_label = "🎬 Movie"
        meta_line = f"{year} · {language} · {genre}"
        ext_url = (
            art.get("imdb_url")
            if art.get("source") == "omdb"
            else art.get("tmdb_url")
        )
        img_style = ""
    else:
        img_src = art.get("album_art_url") or svg_data_uri("fallback_song.svg")
        frame_class = "vs-artwork-frame-song"
        cat_label = "🎵 Song"
        meta_line = f"{artist} · {album} · {language}"
        ext_url = art.get("itunes_url")
        img_style = ' style="object-fit:contain;"'

    vec = [float(row.get(c, 0.0)) for c in FEATURE_COLUMNS]
    tags = (
        row.get("mood_tags")
        if isinstance(row.get("mood_tags"), list)
        else get_mood_tags(vec)
    )
    tags_html = "".join(
        f'<span class="vs-tag-pill">{html.escape(str(t))}</span>' for t in tags
    )

    top_cls = "vs-rec-card vs-rec-top" if rank == 1 else "vs-rec-card"
    rank_html = ""
    if rank is not None:
        r_cls = "vs-rank-badge vs-rank-gold" if rank == 1 else "vs-rank-badge vs-rank-std"
        r_txt = "★ #1 Top Match" if rank == 1 else f"#{rank}"
        rank_html = f'<span class="{r_cls}">{r_txt}</span>'

    sim_html = ""
    if match_percent is not None:
        pct_clamped = max(0.0, min(100.0, float(match_percent)))
        sim_html = (
            f'<div class="vs-sim-row">'
            f'<span class="vs-sim-label">Vibe Match</span>'
            f'<span class="vs-sim-score">{pct_clamped:.1f}%</span>'
            f'</div>'
            f'<div class="vs-progress-track">'
            f'<div class="vs-progress-fill" style="width:{pct_clamped:.1f}%;"></div>'
            f'</div>'
        )

    reason_html = (
        f'<div class="vs-card-reason">{html.escape(match_reason)}</div>'
        if match_reason
        else ""
    )

    ext_html = ""
    if is_movie and art.get("source") == "omdb":
        if ext_url:
            ext_html = (
                f'<a href="{html.escape(str(ext_url), quote=True)}" '
                f'target="_blank" rel="noopener noreferrer" '
                f'class="vs-ext-link">View on IMDb</a>'
            )

        ext_html += (
            '<div style="font-size:0.72rem;color:#94A3B8;">'
            'Movie information and artwork via '
            '<a href="https://www.omdbapi.com/" '
            'target="_blank" rel="noopener noreferrer">OMDb API</a>'
            '</div>'
        )
    elif is_movie and ext_url:
        ext_html = (
            f'<a href="{html.escape(str(ext_url), quote=True)}" '
            f'target="_blank" rel="noopener noreferrer" class="vs-ext-link">'
            f'View on TMDB ↗</a>'
        )
    elif (not is_movie) and art.get("source") == "itunes" and ext_url:
        ext_html = (
            f'<a href="{html.escape(str(ext_url), quote=True)}" '
            f'target="_blank" rel="noopener noreferrer" '
            f'style="display:inline-block;margin:0.55rem 0 0.25rem 0;">'
            f'<img src="{html.escape(ITUNES_BADGE_URL, quote=True)}" '
            f'alt="Get it on iTunes Store" '
            f'style="height:36px;width:auto;display:block;object-fit:contain;"/>'
            f'</a>'
            f'<div style="font-size:0.72rem;color:#94A3B8;margin-bottom:0.15rem;">'
            f'Artwork courtesy of iTunes'
            f'</div>'
        )

    safe_img_src = html.escape(str(img_src), quote=True)

    # Zero leading indentation and no blank lines prevent Markdown from treating HTML as code blocks.
    card_html = (
        f'<div class="{top_cls}">'
        f'<div class="{frame_class}">'
        f'<img src="{safe_img_src}" alt="{title}" loading="lazy"{img_style}/>'
        f'</div>'
        f'<div class="vs-badge-row">{rank_html}<span class="vs-cat-pill">{cat_label}</span></div>'
        f'<div class="vs-card-title">{title}</div>'
        f'<div class="vs-card-meta">{meta_line}</div>'
        f'{sim_html}'
        f'<div class="vs-tags-row">{tags_html}</div>'
        f'<div class="vs-card-desc" style="margin-top:0.42rem;">{desc}</div>'
        f'{reason_html}'
        f'{ext_html}'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

    faved = is_favorite(item_id)
    btn_label = "💔 Remove" if faved else "💜 Favorite"
    if st.button(btn_label, key=f"{key_prefix}_fav_{item_id}", use_container_width=True):
        fav_payload = {k: v for k, v in row.items() if k not in {"mood_tags"}}
        toggle_favorite(fav_payload)
        st.rerun()

    if show_details_expander:
        with st.expander("View vector details"):
            st.markdown(
                f"**Mood Vector V** (`[H, En, Em, Rx]`): `{[round(x, 1) for x in vec]}`"
            )
            cols = st.columns(2)
            for idx, lbl in enumerate(FEATURE_LABELS):
                cols[idx % 2].caption(f"{lbl}: **{vec[idx]:.1f} / 10**")
            if euclidean_distance is not None:
                st.caption(f"Euclidean Distance to U: **{euclidean_distance:.3f}**")
            if is_movie:
                st.caption(f"ID: `{item_id}` · Year: {year}")
                if art.get("source") == "tmdb" and art.get("vote_average"):
                    st.caption(f"TMDB Display Rating: {art['vote_average']:.1f}/10")
                elif art.get("source") == "omdb":
                    st.caption("Poster retrieved through OMDb API.")
                elif art.get("source") == "fallback":
                    st.caption(f"Poster status: {art.get('status', 'Fallback shown')}.")
            else:
                st.caption(f"ID: `{item_id}` · Release: {year} · Genre: {genre}")
                if art.get("source") == "itunes":
                    st.caption("Album artwork provided via the iTunes Search API.")
                else:
                    st.caption(f"Artwork status: {art.get('status', 'Fallback shown')}.")
