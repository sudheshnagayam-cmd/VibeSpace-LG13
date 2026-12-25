"""Spotify Web API integration for retrieving song album artwork and track links.

Uses the official Client Credentials flow with SPOTIFY_CLIENT_ID and
SPOTIFY_CLIENT_SECRET environment variables (or Streamlit secrets).
Strictly used for display metadata AFTER VibeSpace computes mathematical rankings.
Never alters album artwork and never feeds Spotify data into the math engine.
"""

from __future__ import annotations

import os
import re
import time
from typing import Dict, Optional
import requests
from dotenv import load_dotenv

load_dotenv(override=False)

SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"
DEFAULT_TIMEOUT = 8

_TOKEN_STATE: Dict[str, object] = {"access_token": None, "expires_at": 0.0}
_TRACK_CACHE: Dict[str, Dict[str, object]] = {}


def _get_secret(key: str) -> str:
    """Safely read a secret from environment variables or Streamlit secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


def is_spotify_configured() -> bool:
    """Return True if both Spotify Client ID and Client Secret are configured."""
    return bool(_get_secret("SPOTIFY_CLIENT_ID") and _get_secret("SPOTIFY_CLIENT_SECRET"))


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _fallback_result(status: str = "Artwork unavailable") -> Dict[str, object]:
    return {
        "album_art_url": None,
        "spotify_url": None,
        "spotify_id": None,
        "album_name": "",
        "artist_name": "",
        "source": "fallback",
        "status": status,
    }


def _get_access_token(
    session: Optional[requests.Session] = None,
    force_refresh: bool = False,
) -> tuple[Optional[str], str]:
    """Obtain or reuse a cached Spotify Client Credentials token."""
    now = time.time()
    cached_token = _TOKEN_STATE.get("access_token")
    expires_at = float(_TOKEN_STATE.get("expires_at", 0.0))
    if not force_refresh and cached_token and now < expires_at - 60:
        return str(cached_token), "OK"

    client_id = _get_secret("SPOTIFY_CLIENT_ID")
    client_secret = _get_secret("SPOTIFY_CLIENT_SECRET")
    if not client_id or not client_secret:
        return None, "Spotify credentials not configured"

    http = session or requests
    try:
        resp = http.post(
            SPOTIFY_TOKEN_URL,
            data={"grant_type": "client_credentials"},
            auth=(client_id, client_secret),
            timeout=DEFAULT_TIMEOUT,
        )
        if resp.status_code in (400, 401, 403):
            return None, "Spotify authentication failed"
        if resp.status_code == 429:
            return None, "Spotify rate limit reached"
        if resp.status_code != 200:
            return None, f"Spotify token HTTP {resp.status_code}"
        payload = resp.json()
        token = payload.get("access_token")
        expires_in = int(payload.get("expires_in", 3600))
        if not token:
            return None, "Spotify token missing in response"
        _TOKEN_STATE["access_token"] = token
        _TOKEN_STATE["expires_at"] = now + expires_in
        return str(token), "OK"
    except requests.Timeout:
        return None, "Spotify auth timed out"
    except requests.RequestException:
        return None, "Spotify network error"
    except ValueError:
        return None, "Invalid Spotify auth response"


def _score_track_candidate(
    track: Dict[str, object],
    target_title: str,
    target_artist: str,
    target_album: str,
) -> float:
    norm_title = _normalize_text(target_title)
    norm_artist = _normalize_text(target_artist)
    norm_album = _normalize_text(target_album)

    cand_title = _normalize_text(str(track.get("name", "")))
    artists_list = track.get("artists", []) or []
    cand_artists = _normalize_text(" ".join(str(a.get("name", "")) for a in artists_list))
    cand_album = _normalize_text(str((track.get("album") or {}).get("name", "")))

    score = 0.0
    if cand_title == norm_title:
        score += 10.0
    elif norm_title and norm_title in cand_title:
        score += 6.0
    else:
        tw = set(norm_title.split())
        cw = set(cand_title.split())
        if tw:
            score += (len(tw & cw) / len(tw)) * 5.0

    # Match primary artist words
    artist_tokens = {w for w in norm_artist.split() if len(w) > 2}
    if artist_tokens:
        overlap = sum(1 for w in artist_tokens if w in cand_artists)
        score += (overlap / len(artist_tokens)) * 6.0

    if norm_album and (norm_album in cand_album or cand_album in norm_album):
        score += 3.0

    if ((track.get("album") or {}).get("images")):
        score += 1.0

    return score


def _extract_track_info(track: Dict[str, object]) -> Dict[str, object]:
    album = track.get("album") or {}
    images = album.get("images") or []
    # Preserve original unmodified Spotify album artwork URL (prefer ~300-640px image)
    art_url = None
    if images:
        sorted_imgs = sorted(images, key=lambda i: int(i.get("width") or 0), reverse=True)
        chosen = sorted_imgs[0]
        for img in sorted_imgs:
            w = int(img.get("width") or 0)
            if 300 <= w <= 640:
                chosen = img
                break
        art_url = chosen.get("url")
    external = track.get("external_urls") or {}
    spotify_url = external.get("spotify")
    artists = ", ".join(str(a.get("name", "")) for a in (track.get("artists") or []))
    return {
        "album_art_url": art_url,
        "spotify_url": spotify_url,
        "spotify_id": track.get("id"),
        "album_name": str(album.get("name", "")),
        "artist_name": artists,
        "source": "spotify" if art_url else "fallback",
        "status": "OK" if art_url else "No album artwork available",
    }


def fetch_track_metadata(
    title: str,
    artist: str = "",
    album: str = "",
    spotify_id: str = "",
    session: Optional[requests.Session] = None,
) -> Dict[str, object]:
    """Fetch album artwork URL and Spotify track link with safe error handling."""
    cache_key = f"{spotify_id}|{title.strip().lower()}|{artist.strip().lower()}|{album.strip().lower()}"
    if cache_key in _TRACK_CACHE:
        return _TRACK_CACHE[cache_key]

    token, status_msg = _get_access_token(session=session)
    if not token:
        return _fallback_result(status_msg)

    http = session or requests
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    # 1. Direct lookup when verified Spotify track ID exists
    clean_id = str(spotify_id).strip()
    if clean_id:
        try:
            resp = http.get(
                f"{SPOTIFY_API_BASE}/tracks/{clean_id}",
                headers=headers,
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.status_code == 200:
                info = _extract_track_info(resp.json())
                _TRACK_CACHE[cache_key] = info
                return info
            if resp.status_code == 401:
                token, _ = _get_access_token(session=http, force_refresh=True)
                if not token:
                    return _fallback_result("Spotify token renewal failed")
                headers["Authorization"] = f"Bearer {token}"
            elif resp.status_code == 403:
                return _fallback_result("Spotify API access restricted")
            elif resp.status_code == 429:
                return _fallback_result("Spotify rate limit reached")
        except requests.RequestException:
            return _fallback_result("Spotify network error")
        except ValueError:
            return _fallback_result("Invalid Spotify track response")

    # 2. Search track using title, artist, and album metadata
    primary_artist = re.split(r"&|,|ft\.", artist, maxsplit=1)[0].strip()
    query_candidates = []
    if primary_artist:
        query_candidates.append(f"track:{title} artist:{primary_artist}")
        query_candidates.append(f"{title} {primary_artist}")
    else:
        query_candidates.append(title)

    try:
        for q in query_candidates:
            resp = http.get(
                f"{SPOTIFY_API_BASE}/search",
                headers=headers,
                params={"q": q, "type": "track", "limit": 5},
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.status_code == 401:
                token, _ = _get_access_token(session=http, force_refresh=True)
                if not token:
                    return _fallback_result("Spotify token renewal failed")
                headers["Authorization"] = f"Bearer {token}"
                resp = http.get(
                    f"{SPOTIFY_API_BASE}/search",
                    headers=headers,
                    params={"q": q, "type": "track", "limit": 5},
                    timeout=DEFAULT_TIMEOUT,
                )
            if resp.status_code == 403:
                return _fallback_result("Spotify API access restricted")
            if resp.status_code == 429:
                return _fallback_result("Spotify rate limit reached")
            if resp.status_code != 200:
                continue

            tracks = ((resp.json().get("tracks") or {}).get("items")) or []
            if tracks:
                best = max(
                    tracks,
                    key=lambda t: _score_track_candidate(t, title, artist, album),
                )
                info = _extract_track_info(best)
                _TRACK_CACHE[cache_key] = info
                return info

        res = _fallback_result("Track not found on Spotify")
        _TRACK_CACHE[cache_key] = res
        return res
    except requests.Timeout:
        return _fallback_result("Spotify request timed out")
    except requests.RequestException:
        return _fallback_result("Spotify network error")
    except ValueError:
        return _fallback_result("Invalid Spotify JSON response")


def clear_spotify_cache() -> None:
    """Clear in-memory Spotify token and track caches."""
    _TRACK_CACHE.clear()
    _TOKEN_STATE["access_token"] = None
    _TOKEN_STATE["expires_at"] = 0.0
