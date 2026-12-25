"""OMDb fallback provider for movie poster artwork."""

import os
import time
import re
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

load_dotenv(
    dotenv_path=Path(__file__).resolve().parents[1] / ".env",
    override=False
)

OMDB_API_URL = "https://www.omdbapi.com/"
CACHE_TTL = 86400
_CACHE = {}


def get_api_key():
    key = os.getenv("OMDB_API_KEY", "").strip()

    if key:
        return key

    try:
        import streamlit as st
        return str(st.secrets.get("OMDB_API_KEY", "")).strip()
    except Exception:
        return ""


def is_omdb_configured():
    return bool(get_api_key())


def fallback_result(status):
    return {
        "poster_url": None,
        "tmdb_url": None,
        "imdb_url": None,
        "source": "fallback",
        "status": status,
    }


def normalize_title(title):
    return "".join(
        char for char in str(title).casefold()
        if char.isalnum()
    )


def fetch_omdb_metadata(title, release_year, session=None):
    """Retrieve a poster from the standard OMDb movie API."""

    cache_key = (normalize_title(title), str(release_year))
    now = time.monotonic()

    if session is None and cache_key in _CACHE:
        expiry, payload = _CACHE[cache_key]

        if now < expiry:
            return payload

        _CACHE.pop(cache_key, None)

    api_key = get_api_key()

    if not api_key:
        return fallback_result("OMDb API key not configured")

    http = session or requests

    try:
        response = http.get(
            OMDB_API_URL,
            params={
                "apikey": api_key,
                "t": title,
                "y": str(release_year),
                "type": "movie",
            },
            timeout=(3.5, 6.0),
        )

        if response.status_code != 200:
            return fallback_result(
                f"OMDb HTTP {response.status_code}"
            )

        data = response.json()

        if data.get("Response") != "True":
            return fallback_result("Movie not found on OMDb")

        if normalize_title(data.get("Title", "")) != normalize_title(title):
            return fallback_result("OMDb title mismatch")

        if str(data.get("Year", ""))[:4] != str(release_year):
            return fallback_result("OMDb release year mismatch")

        if data.get("Type") != "movie":
            return fallback_result("OMDb result is not a movie")

        poster = str(data.get("Poster", "") or "")
        parsed = urlparse(poster)

        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            return fallback_result("OMDb poster unavailable")

        imdb_id = str(data.get("imdbID", ""))

        imdb_url = (
            f"https://www.imdb.com/title/{imdb_id}/"
            if re.fullmatch(r"tt\d+", imdb_id)
            else None
        )

        result = {
            "poster_url": poster,
            "tmdb_url": None,
            "imdb_url": imdb_url,
            "imdb_id": imdb_id,
            "overview": data.get("Plot", ""),
            "source": "omdb",
            "status": "OK",
        }

        if session is None:
            _CACHE[cache_key] = (
                time.monotonic() + CACHE_TTL,
                result,
            )

        return result

    except (requests.RequestException, ValueError, TypeError):
        return fallback_result("OMDb network or response error")


def clear_omdb_cache():
    _CACHE.clear()
