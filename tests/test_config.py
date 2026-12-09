from __future__ import annotations

from memserv.config import display_url, load_settings


def test_load_settings_reads_explicit_base_urls() -> None:
    settings = load_settings(
        {
            "MEMSERV_EMBED_BASE_URL": "https://home.example/v1",
            "MEMSERV_DECISION_BASE_URL": "https://home.example/v1",
            "MEMSERV_DECISION_MIN_CONFIDENCE": "0.7",
            "MEMSERV_DECISION_MAX_TOKENS": "4096",
        }
    )
    assert settings.embed_base_url == "https://home.example/v1"
    assert settings.decision_base_url == "https://home.example/v1"
    assert settings.decision_min_confidence == 0.7
    assert settings.decision_max_tokens == 4096


def test_empty_base_url_is_none() -> None:
    settings = load_settings({"MEMSERV_EMBED_BASE_URL": "  "})
    assert settings.embed_base_url is None


def test_display_url_redacts_credentials() -> None:
    assert display_url("https://user:pass@example.test/v1?x=1") == (
        "https://example.test/v1?x=1"
    )
    assert display_url("http://localhost:8080") == "http://localhost:8080"
    assert display_url(None) is None
