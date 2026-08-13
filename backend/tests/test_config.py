from __future__ import annotations

from pathlib import Path

import pytest

from fauna_rag_api.config import ApiSettings
from fauna_rag_scraper.config import ConfigurationError


def _settings_without_dotenv() -> ApiSettings:
    return ApiSettings(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_api_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "API_HOST",
        "API_PORT",
        "RETRIEVAL_CACHE_DIRECTORY",
        "RETRIEVAL_TOP_K",
        "MIN_RETRIEVAL_SCORE",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = _settings_without_dotenv()

    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.retrieval_cache_directory == Path("data/local-cache/retrieval")
    assert settings.retrieval_top_k == 20
    assert settings.min_retrieval_score == 0.0


def test_api_settings_read_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_HOST", "0.0.0.0")
    monkeypatch.setenv("API_PORT", "8080")
    monkeypatch.setenv("RETRIEVAL_CACHE_DIRECTORY", str(tmp_path / "retrieval"))
    monkeypatch.setenv("RETRIEVAL_TOP_K", "12")
    monkeypatch.setenv("MIN_RETRIEVAL_SCORE", "0.25")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "fauna-rag-test")

    settings = _settings_without_dotenv()

    assert settings.api_host == "0.0.0.0"
    assert settings.api_port == 8080
    assert settings.retrieval_cache_directory == tmp_path / "retrieval"
    assert settings.retrieval_top_k == 12
    assert settings.min_retrieval_score == 0.25
    assert settings.require_query_embedding_project() == "fauna-rag-test"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("API_PORT", "0"),
        ("API_PORT", "65536"),
        ("RETRIEVAL_TOP_K", "0"),
        ("RETRIEVAL_TOP_K", "101"),
        ("MIN_RETRIEVAL_SCORE", "-1.1"),
        ("MIN_RETRIEVAL_SCORE", "1.1"),
    ],
)
def test_api_settings_reject_invalid_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError):
        _settings_without_dotenv()


def test_query_embedding_requires_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    with pytest.raises(ConfigurationError, match="backend de retrieval"):
        _settings_without_dotenv().require_query_embedding_project()
