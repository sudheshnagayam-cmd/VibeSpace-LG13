"""iTunes Search API integration for song album artwork and iTunes Store links.

Does not require API keys or a paid subscription. Used strictly for display
artwork and attribution links AFTER VibeSpace computes mathematical rankings.
"""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import requests

ITUNES_SEARCH_URL = "https://itunes.apple.com/search"
DEFAULT_TIMEOUT: Tuple[float, float] = (4.0, 8.0)
CACHE_TTL_SECONDS = 86400
ITUNES_BADGE_URL = (
    "https://marketing.services.apple/api/storage/images/"
    "64e3de01fe821600071349d4/en-us-large%401x.png"
)

_VARIANT_WORDS = {
    "remix",
    "karaoke",
    "instrumental",
    "live",
    "cover",
    "mix",
    "slowed",
    "reverb",
    "lofi",
    "8d",
    "tribute",
    "acoustic",
}

_ITUNES_CACHE: Dict[str, Tuple[float, Dict[str, object]]] = {}


def normalize(text: str) -> str:
    """Normalize text for accurate song, artist, and album matching."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    return re.sub(r"[^\w]+", " ", text).strip()


def fallback_result(status: str) -> Dict[str, object]:
    """Return a safe fallback when iTunes artwork is unavailable."""
    return {
        "album_art_url": None,
        "itunes_url": None,
        "album_name": "",
        "artist_name": "",
        "source": "fallback",
        "status": status,
    }


def valid_artwork_url(url: str) -> bool:
    """Validate that artwork URL uses HTTPS on Apple's official mzstatic CDN."""
    parsed = urlparse(str(url))
    host = parsed.hostname or ""
    return parsed.scheme == "https" and host.endswith(".mzstatic.com")


def valid_store_url(url: str) -> bool:
    """Validate that link uses HTTPS on an official Apple Music / iTunes domain."""
    parsed = urlparse(str(url))
    return parsed.scheme == "https" and parsed.hostname in {
        "music.apple.com",
        "itunes.apple.com",
    }


def _high_res_artwork_url(url: str) -> str:
    """Request the unmodified 600×600 square version from Apple's official CDN."""
    if not url:
        return url
    return re.sub(r"/\d+x\d+bb\.", "/600x600bb.", url)


def _split_artists(artist: str) -> list[str]:
    """Split multi-artist credits into individual cleaned names."""
    parts = re.split(r",|&|\bfeat\.?\b|\bft\.?\b", str(artist), flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


def _score_track(
    track: Dict[str, object],
    target_title: str,
    artist_names: list[str],
    target_album: str,
) -> float:
    """Score an iTunes Search API track candidate using title, artist, album, and version."""
    if track.get("kind") != "song":
        return -1.0

    artwork = str(track.get("artworkUrl100", ""))
    store_url = str(track.get("trackViewUrl", ""))
    if not valid_artwork_url(artwork) or not valid_store_url(store_url):
        return -1.0

    candidate_title = normalize(str(track.get("trackName", "")))
    candidate_artist = normalize(str(track.get("artistName", "")))
    candidate_album = normalize(str(track.get("collectionName", "")))

    score = 0.0

    # Title matching
    if candidate_title == target_title:
        score += 10.0
    elif candidate_title.startswith(target_title + " "):
        # Allow soundtrack suffixes like "(From ...)" while penalizing unwanted variants
        score += 7.0
    else:
        return -1.0

    # Artist matching: accept best match among credited artists (handles featured vocalists)
    if artist_names:
        cand_tokens = set(candidate_artist.split())
        best_overlap = 0.0
        for name in artist_names:
            toks = set(normalize(name).split())
            if toks:
                overlap = len(toks & cand_tokens) / len(toks)
                best_overlap = max(best_overlap, overlap)
        if best_overlap < 0.75:
            return -1.0
        score += best_overlap * 6.0

    # Album matching boosts confidence when multiple releases share a title
    if target_album and candidate_album:
        if target_album == candidate_album:
            score += 4.0
        elif target_album in candidate_album or candidate_album in target_album:
            score += 3.0

    # Penalize unwanted alternate versions unless explicitly part of the requested title
    target_words = set(target_title.split())
    extra_words = set(candidate_title.split()) - target_words
    if _VARIANT_WORDS & extra_words:
        score -= 8.0

    return score


def fetch_itunes_metadata(
    title: str,
    artist: str = "",
    album: str = "",
    country: str = "IN",
    session: Optional[requests.Session] = None,
) -> Dict[str, object]:
    """Retrieve official album artwork and iTunes Store link for a matching song."""
    clean_title = str(title or "").strip()
    if not clean_title:
        return fallback_result("Song title missing")

    cache_key = f"{clean_title.lower()}|{str(artist).strip().lower()}|{str(album).strip().lower()}|{country}"
    now = time.monotonic()
    cached = _ITUNES_CACHE.get(cache_key)
    if cached is not None:
        expires_at, payload = cached
        if now < expires_at:
            return payload
        _ITUNES_CACHE.pop(cache_key, None)

    target_title = normalize(clean_title)
    artist_names = _split_artists(artist)
    primary_artist = artist_names[0] if artist_names else ""
    target_album = normalize(album)
    http = session or requests

    try:
        response = http.get(
            ITUNES_SEARCH_URL,
            params={
                "term": f"{clean_title} {primary_artist}".strip(),
                "media": "music",
                "entity": "song",
                "country": country,
                "limit": 15,
            },
            timeout=DEFAULT_TIMEOUT,
        )

        if response.status_code == 429:
            return fallback_result("iTunes rate limit reached")
        if response.status_code != 200:
            return fallback_result(f"iTunes HTTP {response.status_code}")

        results = response.json().get("results", [])
        best_track = None
        best_score = -1.0

        for track in results:
            score = _score_track(track, target_title, artist_names, target_album)
            if score > best_score:
                best_score = score
                best_track = track

        if best_track is None or best_score < 7.0:
            return fallback_result("No matching song found")

        raw_art = str(best_track.get("artworkUrl100", ""))
        art_url = _high_res_artwork_url(raw_art)
        if not valid_artwork_url(art_url):
            art_url = raw_art

        payload = {
            "album_art_url": art_url,
            "itunes_url": best_track.get("trackViewUrl"),
            "album_name": best_track.get("collectionName", ""),
            "artist_name": best_track.get("artistName", ""),
            "source": "itunes",
            "status": "OK",
        }
        _ITUNES_CACHE[cache_key] = (time.monotonic() + CACHE_TTL_SECONDS, payload)
        return payload

    except requests.Timeout:
        return fallback_result("iTunes request timed out")
    except (requests.RequestException, ValueError, TypeError):
        return fallback_result("iTunes artwork unavailable")


def clear_itunes_cache() -> None:
    """Clear in-memory iTunes metadata cache."""
    _ITUNES_CACHE.clear()



def clear_itunes_cache() -> None:
    """Clear in-memory iTunes metadata cache."""
    _ITUNES_CACHE.clear()