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


def test_custom_embedding_endpoint_does_not_forward_dimensions() -> None:
    from memserv.config import Settings
    from memserv.embed import _openai_api_dimensions

    custom = Settings(
        embed_dim=2560, embed_base_url="https://home.example/v1"
    )
    official = Settings(
        embed_dim=1024, embed_base_url="https://api.openai.com/v1"
    )
    local = Settings(embed_dim=1024)

    assert _openai_api_dimensions(custom) is None
    assert _openai_api_dimensions(official) == 1024
    assert _openai_api_dimensions(local) == 1024


def test_load_settings_rejects_bad_decision_settings() -> None:
    import pytest

    with pytest.raises(ValueError, match="MEMSERV_DECISION_MIN_CONFIDENCE"):
        load_settings({"MEMSERV_DECISION_MIN_CONFIDENCE": "2"})
    with pytest.raises(ValueError, match="must be a number"):
        load_settings({"MEMSERV_DECISION_MIN_CONFIDENCE": "abc"})
    with pytest.raises(ValueError, match="MEMSERV_POLICY_TIMEOUT"):
        load_settings({"MEMSERV_POLICY_TIMEOUT": "0"})
    with pytest.raises(ValueError, match="must be a number"):
        load_settings({"MEMSERV_POLICY_TIMEOUT": "soon"})
