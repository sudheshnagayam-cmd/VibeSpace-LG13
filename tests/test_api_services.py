"""Automated tests for TMDB, iTunes, and legacy Spotify services using mocks."""

from unittest.mock import MagicMock
import requests

from services import itunes_service, spotify_service, tmdb_service
from services.recommendation_service import compute_recommendations, filter_catalog
from utils.data_loader import load_all_datasets


def _mock_response(status_code: int, json_data: dict | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    return resp


# ---- TMDB tests ----

def test_tmdb_missing_token_uses_fallback(monkeypatch):
    tmdb_service.clear_tmdb_cache()
    monkeypatch.setattr(tmdb_service, "_get_secret", lambda k: "")
    res = tmdb_service.fetch_movie_metadata("RRR", 2022, "Telugu")
    assert res["source"] == "fallback"
    assert res["poster_url"] is None


def test_tmdb_success_and_error_handling(monkeypatch):
    tmdb_service.clear_tmdb_cache()
    monkeypatch.setattr(tmdb_service, "_get_secret", lambda k: "fake_token_value")

    session = MagicMock()
    session.get.side_effect = [
        _mock_response(
            200,
            {"images": {"secure_base_url": "https://image.tmdb.org/t/p/", "poster_sizes": ["w500"]}},
        ),
        _mock_response(
            200,
            {
                "results": [
                    {
                        "id": 579974,
                        "title": "RRR",
                        "original_title": "RRR",
                        "release_date": "2022-03-24",
                        "original_language": "te",
                        "poster_path": "/example_poster.jpg",
                        "overview": "Test overview",
                        "vote_average": 7.8,
                    }
                ]
            },
        ),
    ]
    res = tmdb_service.fetch_movie_metadata("RRR", 2022, "Telugu", session=session)
    assert res["source"] == "tmdb"
    assert res["poster_url"] == "https://image.tmdb.org/t/p/w500/example_poster.jpg"
    assert res["tmdb_url"] == "https://www.themoviedb.org/movie/579974"

    # Rate limit / network failure gracefully falls back
    tmdb_service.clear_tmdb_cache()
    session_fail = MagicMock()
    session_fail.get.side_effect = requests.ConnectionError("offline")
    res_fail = tmdb_service.fetch_movie_metadata("Inception", 2010, "English", session=session_fail)
    assert res_fail["source"] == "fallback"


def test_tmdb_cleans_float_id_and_bearer_prefix(monkeypatch):
    assert tmdb_service._clean_tmdb_id("579974.0") == "579974"
    assert tmdb_service._clean_tmdb_id("nan") == ""
    assert tmdb_service._clean_bearer_token("Bearer abc123") == "abc123"


def test_tmdb_network_backoff_avoids_repeated_hangs(monkeypatch):
    tmdb_service.clear_tmdb_cache()
    monkeypatch.setattr(tmdb_service, "_get_secret", lambda k: "fake_token_value")
    calls = {"count": 0}

    def fake_get(*args, **kwargs):
        calls["count"] += 1
        raise requests.ConnectTimeout("timed out")

    monkeypatch.setattr(requests, "get", fake_get)
    res1 = tmdb_service.fetch_movie_metadata("RRR", 2022, "Telugu")
    res2 = tmdb_service.fetch_movie_metadata("Interstellar", 2014, "English")
    assert res1["source"] == "fallback"
    assert res2["source"] == "fallback"
    # Second call should short-circuit immediately without hitting requests.get again
    assert calls["count"] == 1
    tmdb_service.clear_tmdb_cache()


# ---- iTunes tests (active song artwork provider) ----

def test_itunes_missing_title_uses_fallback():
    res = itunes_service.fetch_itunes_metadata("   ", "Some Artist")
    assert res["source"] == "fallback"
    assert res["album_art_url"] is None


def test_itunes_accurate_matching_and_avoids_variants():
    itunes_service.clear_itunes_cache()
    session = MagicMock()
    session.get.return_value = _mock_response(
        200,
        {
            "results": [
                {
                    "kind": "song",
                    "trackName": "Naatu Naatu (Remix)",
                    "artistName": "Rahul Sipligunj & Kaala Bhairava",
                    "collectionName": "RRR Remix Pack",
                    "artworkUrl100": "https://is1-ssl.mzstatic.com/image/thumb/Music/remix/100x100bb.jpg",
                    "trackViewUrl": "https://music.apple.com/in/album/naatu-remix/111",
                },
                {
                    "kind": "song",
                    "trackName": "Naatu Naatu",
                    "artistName": "Rahul Sipligunj & Kaala Bhairava",
                    "collectionName": "RRR (Original Motion Picture Soundtrack)",
                    "artworkUrl100": "https://is1-ssl.mzstatic.com/image/thumb/Music/orig/100x100bb.jpg",
                    "trackViewUrl": "https://music.apple.com/in/album/naatu-naatu/222",
                },
                {
                    "kind": "song",
                    "trackName": "Naatu Naatu",
                    "artistName": "Random Cover Band",
                    "collectionName": "Tribute Hits",
                    "artworkUrl100": "https://is1-ssl.mzstatic.com/image/thumb/Music/cover/100x100bb.jpg",
                    "trackViewUrl": "https://music.apple.com/in/album/naatu-cover/333",
                },
            ]
        },
    )
    info = itunes_service.fetch_itunes_metadata(
        "Naatu Naatu",
        "Rahul Sipligunj & Kaala Bhairava",
        "RRR",
        session=session,
    )
    assert info["source"] == "itunes"
    assert info["itunes_url"] == "https://music.apple.com/in/album/naatu-naatu/222"
    assert info["album_art_url"] == "https://is1-ssl.mzstatic.com/image/thumb/Music/orig/600x600bb.jpg"
    assert "RRR" in info["album_name"]


def test_itunes_rejects_untrusted_domains():
    itunes_service.clear_itunes_cache()
    session = MagicMock()
    session.get.return_value = _mock_response(
        200,
        {
            "results": [
                {
                    "kind": "song",
                    "trackName": "Happy",
                    "artistName": "Pharrell Williams",
                    "collectionName": "G I R L",
                    "artworkUrl100": "https://evil.example.com/100x100bb.jpg",
                    "trackViewUrl": "https://music.apple.com/in/album/happy/1",
                },
                {
                    "kind": "song",
                    "trackName": "Happy",
                    "artistName": "Pharrell Williams",
                    "collectionName": "G I R L",
                    "artworkUrl100": "https://is1-ssl.mzstatic.com/image/thumb/Music/1/100x100bb.jpg",
                    "trackViewUrl": "http://music.apple.com/insecure",
                },
            ]
        },
    )
    info = itunes_service.fetch_itunes_metadata("Happy", "Pharrell Williams", "G I R L", session=session)
    assert info["source"] == "fallback"


def test_itunes_http_and_network_failure_fallback():
    itunes_service.clear_itunes_cache()
    session_429 = MagicMock()
    session_429.get.return_value = _mock_response(429, {})
    res_429 = itunes_service.fetch_itunes_metadata("Kesariya", "Arijit Singh", "Brahmastra", session=session_429)
    assert res_429["source"] == "fallback"
    assert "rate limit" in res_429["status"].lower()

    session_err = MagicMock()
    session_err.get.side_effect = requests.ConnectionError("offline")
    res_err = itunes_service.fetch_itunes_metadata("Kesariya", "Arijit Singh", "Brahmastra", session=session_err)
    assert res_err["source"] == "fallback"


# ---- Legacy Spotify tests (retained for compatibility) ----

def test_spotify_token_and_track_fetch_with_mocks(monkeypatch):
    spotify_service.clear_spotify_cache()
    monkeypatch.setattr(spotify_service, "_get_secret", lambda k: "fake_cred")

    session = MagicMock()
    session.post.return_value = _mock_response(200, {"access_token": "tok123", "expires_in": 3600})
    session.get.return_value = _mock_response(
        200,
        {
            "tracks": {
                "items": [
                    {
                        "id": "track123",
                        "name": "Naatu Naatu",
                        "artists": [{"name": "Rahul Sipligunj"}],
                        "album": {
                            "name": "RRR",
                            "images": [{"url": "https://i.scdn.co/image/test640", "width": 640}],
                        },
                        "external_urls": {"spotify": "https://open.spotify.com/track/track123"},
                    }
                ]
            }
        },
    )
    info = spotify_service.fetch_track_metadata("Naatu Naatu", "Rahul Sipligunj", "RRR", session=session)
    assert info["source"] == "spotify"
    assert info["album_art_url"] == "https://i.scdn.co/image/test640"
    assert info["spotify_url"] == "https://open.spotify.com/track/track123"


def test_spotify_restricted_tier_fallback(monkeypatch):
    spotify_service.clear_spotify_cache()
    monkeypatch.setattr(spotify_service, "_get_secret", lambda k: "fake_cred")

    session = MagicMock()
    session.post.return_value = _mock_response(200, {"access_token": "tok123", "expires_in": 3600})
    session.get.return_value = _mock_response(403, {"error": {"message": "Forbidden"}})
    info = spotify_service.fetch_track_metadata("Happy", "Pharrell Williams", session=session)
    assert info["source"] == "fallback"
    assert "restricted" in info["status"].lower()


def test_api_failure_does_not_break_recommendations(monkeypatch):
    monkeypatch.setattr(tmdb_service, "_get_secret", lambda k: "")
    monkeypatch.setattr(spotify_service, "_get_secret", lambda k: "")
    bundle = load_all_datasets()
    catalog = filter_catalog(bundle["movies"], bundle["songs"])
    rec = compute_recommendations(catalog, [8.0, 8.0, 5.0, 4.0], top_n=5)
    assert rec["ok"] is True
    assert len(rec["results"]) == 5
