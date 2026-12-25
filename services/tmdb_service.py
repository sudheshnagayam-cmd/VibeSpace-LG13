"""TMDB API integration for retrieving movie posters and display metadata.

Uses Bearer token authentication via TMDB_ACCESS_TOKEN environment variable
(or Streamlit secrets). Never hardcodes, prints, or exposes credentials.
All mathematical recommendations work independently when this service is offline.
"""

from __future__ import annotations

import os
import re
import time
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse
import requests
from dotenv import load_dotenv

load_dotenv(override=False)

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_WEB_MOVIE_BASE = "https://www.themoviedb.org/movie"
DEFAULT_TIMEOUT: Tuple[float, float] = (3.5, 6.0)
CACHE_TTL_SECONDS = 86400
NETWORK_BACKOFF_SECONDS = 60.0
LANGUAGE_CODE_MAP = {
    "Telugu": "te",
    "Hindi": "hi",
    "Tamil": "ta",
    "English": "en",
}

_CONFIG_CACHE: Dict[str, object] = {}
_MOVIE_CACHE: Dict[str, Tuple[float, Dict[str, object]]] = {}
_NETWORK_STATE: Dict[str, object] = {"backoff_until": 0.0, "last_status": "Not checked"}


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


def _clean_bearer_token(raw_token: str) -> str:
    """Strip any accidental leading 'Bearer ' prefix without exposing the token."""
    token = str(raw_token).strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    return token


def is_tmdb_configured() -> bool:
    """Return True if a non-empty TMDB access token is configured."""
    return bool(_clean_bearer_token(_get_secret("TMDB_ACCESS_TOKEN")))


def get_tmdb_status() -> str:
    """Return a concise non-sensitive status label for UI display."""
    if not is_tmdb_configured():
        return "Offline fallback (no token)"
    last = str(_NETWORK_STATE.get("last_status", "Not checked"))
    if time.monotonic() < float(_NETWORK_STATE.get("backoff_until", 0.0)):
        return f"Unreachable ({last})"
    if last == "OK":
        return "Connected"
    return "Configured"


def _normalize_title(text: str) -> str:
    """Normalize a title string for accurate matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _valid_poster_url(url: str) -> bool:
    parsed = urlparse(str(url))
    return parsed.scheme == "https" and (parsed.hostname or "").endswith("tmdb.org")


def _fallback_result(status: str = "Poster unavailable") -> Dict[str, object]:
    """Return a clean fallback movie artwork payload."""
    return {
        "poster_url": None,
        "tmdb_url": None,
        "tmdb_id": None,
        "overview": "",
        "vote_average": None,
        "source": "fallback",
        "status": status,
    }


def _headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }


def _record_network_failure(status: str, use_backoff: bool) -> None:
    _NETWORK_STATE["last_status"] = status
    if use_backoff:
        _NETWORK_STATE["backoff_until"] = time.monotonic() + NETWORK_BACKOFF_SECONDS


def _get_image_config(
    token: str,
    session: Optional[requests.Session] = None,
    use_backoff: bool = True,
) -> Dict[str, str]:
    """Retrieve secure base URL and preferred poster size from TMDB /configuration."""
    if _CONFIG_CACHE:
        return {
            "base_url": str(_CONFIG_CACHE["base_url"]),
            "poster_size": str(_CONFIG_CACHE["poster_size"]),
        }
    http = session or requests
    try:
        resp = http.get(
            f"{TMDB_API_BASE}/configuration",
            headers=_headers(token),
            timeout=DEFAULT_TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            images = data.get("images", {})
            base_url = str(images.get("secure_base_url", "https://image.tmdb.org/t/p/"))
            if not base_url.startswith("https://"):
                base_url = "https://image.tmdb.org/t/p/"
            if not base_url.endswith("/"):
                base_url += "/"
            sizes = images.get("poster_sizes", ["w500", "w342", "original"])
            preferred = "w500"
            if preferred not in sizes:
                for alt in ("w342", "w780", "original"):
                    if alt in sizes:
                        preferred = alt
                        break
                else:
                    preferred = sizes[-1] if sizes else "original"
            _CONFIG_CACHE["base_url"] = base_url
            _CONFIG_CACHE["poster_size"] = preferred
            return {"base_url": base_url, "poster_size": preferred}
        if resp.status_code in (401, 403):
            _NETWORK_STATE["last_status"] = "Auth failed"
    except requests.Timeout:
        _record_network_failure("Timed out", use_backoff=use_backoff)
    except requests.RequestException:
        _record_network_failure("Network unreachable", use_backoff=use_backoff)
    except ValueError:
        pass
    # Safe documented HTTPS default if configuration endpoint momentarily fails
    return {"base_url": "https://image.tmdb.org/t/p/", "poster_size": "w500"}


def _score_movie_candidate(
    candidate: Dict[str, object],
    target_title: str,
    target_year: int,
    target_lang_code: str,
) -> float:
    """Rank TMDB search results using title, release year, and original language."""
    norm_target = _normalize_title(target_title)
    cand_title = _normalize_title(str(candidate.get("title", "")))
    cand_orig = _normalize_title(str(candidate.get("original_title", "")))
    score = 0.0

    if cand_title == norm_target or cand_orig == norm_target:
        score += 10.0
    elif norm_target and (norm_target in cand_title or norm_target in cand_orig):
        score += 5.0
    else:
        target_words = set(norm_target.split())
        cand_words = set(cand_title.split()) | set(cand_orig.split())
        if target_words:
            overlap = len(target_words & cand_words) / len(target_words)
            score += overlap * 4.0

    release_date = str(candidate.get("release_date", ""))
    if release_date and len(release_date) >= 4 and release_date[:4].isdigit() and target_year:
        year_diff = abs(int(release_date[:4]) - int(target_year))
        if year_diff == 0:
            score += 6.0
        elif year_diff == 1:
            score += 3.0
        elif year_diff > 3:
            score -= 2.5

    if target_lang_code and str(candidate.get("original_language", "")) == target_lang_code:
        score += 3.0

    if candidate.get("poster_path"):
        score += 1.0

    return score


def _clean_tmdb_id(tmdb_id: str) -> str:
    """Normalize optional TMDB ID strings (handles pandas float formatting like '579974.0')."""
    text = str(tmdb_id or "").strip()
    if not text or text.lower() == "nan":
        return ""
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text if text.isdigit() else ""


def fetch_movie_metadata(
    title: str,
    release_year: int,
    language: str = "",
    tmdb_id: str = "",
    session: Optional[requests.Session] = None,
) -> Dict[str, object]:
    """Fetch poster URL and display metadata for one movie with safe caching & fallbacks."""
    clean_id = _clean_tmdb_id(tmdb_id)
    cache_key = f"{clean_id}|{title.strip().lower()}|{release_year}|{language.strip().lower()}"
    now = time.monotonic()

    # Only use cache entries that haven't expired (never permanently cache transient failures)
    cached = _MOVIE_CACHE.get(cache_key)
    if cached is not None:
        expires_at, payload = cached
        if now < expires_at:
            return payload
        _MOVIE_CACHE.pop(cache_key, None)

    token = _clean_bearer_token(_get_secret("TMDB_ACCESS_TOKEN"))
    if not token:
        return _fallback_result("TMDB credentials not configured")

    # Circuit breaker: avoid stalling every movie card when TMDB is unreachable on this network
    use_backoff = session is None
    if use_backoff and now < float(_NETWORK_STATE.get("backoff_until", 0.0)):
        last_status = str(_NETWORK_STATE.get("last_status", "Network unreachable"))
        return _fallback_result(f"TMDB {last_status.lower()}")

    http = session or requests
    config = _get_image_config(token, session=http, use_backoff=use_backoff)

    # If /configuration just triggered backoff (network unreachable), bail out immediately
    if use_backoff and time.monotonic() < float(_NETWORK_STATE.get("backoff_until", 0.0)):
        last_status = str(_NETWORK_STATE.get("last_status", "Network unreachable"))
        return _fallback_result(f"TMDB {last_status.lower()}")

    def _build_from_movie(movie_obj: Dict[str, object]) -> Dict[str, object]:
        mid = movie_obj.get("id")
        poster_path = movie_obj.get("poster_path")
        poster_url = (
            f"{config['base_url']}{config['poster_size']}{poster_path}"
            if poster_path
            else None
        )
        if poster_url and not _valid_poster_url(poster_url):
            poster_url = None
        tmdb_url = f"{TMDB_WEB_MOVIE_BASE}/{mid}" if mid else None
        _NETWORK_STATE["last_status"] = "OK"
        _NETWORK_STATE["backoff_until"] = 0.0
        return {
            "poster_url": poster_url,
            "tmdb_url": tmdb_url,
            "tmdb_id": mid,
            "overview": str(movie_obj.get("overview", "")).strip(),
            "vote_average": movie_obj.get("vote_average"),
            "source": "tmdb" if poster_url else "fallback",
            "status": "OK" if poster_url else "No poster available on TMDB",
        }

    # 1. Direct lookup if verified TMDB ID is supplied
    if clean_id:
        try:
            resp = http.get(
                f"{TMDB_API_BASE}/movie/{clean_id}",
                headers=_headers(token),
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.status_code == 200:
                res = _build_from_movie(resp.json())
                _MOVIE_CACHE[cache_key] = (time.monotonic() + CACHE_TTL_SECONDS, res)
                return res
            if resp.status_code in (401, 403):
                _NETWORK_STATE["last_status"] = "Auth failed"
                return _fallback_result("TMDB authentication failed")
            if resp.status_code == 429:
                _NETWORK_STATE["last_status"] = "Rate limited"
                return _fallback_result("TMDB rate limit reached")
        except requests.Timeout:
            _record_network_failure("Timed out", use_backoff=use_backoff)
            return _fallback_result("TMDB request timed out")
        except requests.RequestException:
            _record_network_failure("Network unreachable", use_backoff=use_backoff)
            return _fallback_result("TMDB network error")
        except ValueError:
            return _fallback_result("Invalid TMDB response")

    # 2. Search by title and release year
    lang_code = LANGUAGE_CODE_MAP.get(language.strip(), "")
    try:
        params: Dict[str, object] = {
            "query": title,
            "include_adult": "false",
            "page": 1,
        }
        if release_year and int(release_year) > 1900:
            params["year"] = int(release_year)

        resp = http.get(
            f"{TMDB_API_BASE}/search/movie",
            headers=_headers(token),
            params=params,
            timeout=DEFAULT_TIMEOUT,
        )
        if resp.status_code in (401, 403):
            _NETWORK_STATE["last_status"] = "Auth failed"
            return _fallback_result("TMDB authentication failed")
        if resp.status_code == 429:
            _NETWORK_STATE["last_status"] = "Rate limited"
            return _fallback_result("TMDB rate limit reached")
        if resp.status_code != 200:
            return _fallback_result(f"TMDB HTTP {resp.status_code}")

        results = resp.json().get("results", [])
        # Retry without year constraint if no exact-year results appeared
        if not results and "year" in params:
            params.pop("year", None)
            resp2 = http.get(
                f"{TMDB_API_BASE}/search/movie",
                headers=_headers(token),
                params=params,
                timeout=DEFAULT_TIMEOUT,
            )
            if resp2.status_code == 200:
                results = resp2.json().get("results", [])

        if not results:
            res = _fallback_result("Movie not found on TMDB")
            # Short TTL for "not found" so catalog updates retry promptly
            _MOVIE_CACHE[cache_key] = (time.monotonic() + 3600, res)
            return res

        best = max(
            results,
            key=lambda c: _score_movie_candidate(c, title, int(release_year or 0), lang_code),
        )
        res = _build_from_movie(best)
        ttl = CACHE_TTL_SECONDS if res["source"] == "tmdb" else 3600
        _MOVIE_CACHE[cache_key] = (time.monotonic() + ttl, res)
        return res
    except requests.Timeout:
        _record_network_failure("Timed out", use_backoff=use_backoff)
        return _fallback_result("TMDB request timed out")
    except requests.RequestException:
        _record_network_failure("Network unreachable", use_backoff=use_backoff)
        return _fallback_result("TMDB network error")
    except ValueError:
        return _fallback_result("Invalid TMDB JSON response")


def clear_tmdb_cache() -> None:
    """Clear in-memory TMDB lookup cache and reset network backoff."""
    _MOVIE_CACHE.clear()
    _CONFIG_CACHE.clear()
    _NETWORK_STATE["backoff_until"] = 0.0
    _NETWORK_STATE["last_status"] = "Not checked"
