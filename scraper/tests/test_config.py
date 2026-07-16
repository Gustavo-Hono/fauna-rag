from __future__ import annotations

from pathlib import Path

import pytest

from fauna_rag_scraper.config import ConfigurationError, load_sources


def test_load_project_source_configuration() -> None:
    project_root = Path(__file__).parents[2]
    sources = load_sources(project_root / "config" / "sources.yaml")

    assert [source.id for source in sources] == ["icmbio-livro-vermelho"]
    assert sources[0].allowed_domains == ["www.gov.br"]
    assert sources[0].expected_min_documents == 7


def test_source_without_expected_minimum_remains_valid(tmp_path: Path) -> None:
    config = tmp_path / "sources.yaml"
    config.write_text(
        """
sources:
  - id: fonte
    name: Fonte
    publisher: ICMBio
    category: teste
    allowed_domains: [www.gov.br]
    start_urls: [https://www.gov.br/documentos]
""",
        encoding="utf-8",
    )

    assert load_sources(config)[0].expected_min_documents is None


def test_rejects_non_positive_expected_minimum(tmp_path: Path) -> None:
    config = tmp_path / "sources.yaml"
    config.write_text(
        """
sources:
  - id: fonte
    name: Fonte
    publisher: ICMBio
    category: teste
    allowed_domains: [www.gov.br]
    start_urls: [https://www.gov.br/documentos]
    expected_min_documents: 0
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError):
        load_sources(config)


def test_rejects_start_url_outside_allowlist(tmp_path: Path) -> None:
    config = tmp_path / "sources.yaml"
    config.write_text(
        """
sources:
  - id: fonte
    name: Fonte
    publisher: ICMBio
    category: teste
    allowed_domains: [www.gov.br]
    start_urls: [https://evil.example/documentos]
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError):
        load_sources(config)


def test_rejects_duplicate_source_ids(tmp_path: Path) -> None:
    config = tmp_path / "sources.yaml"
    config.write_text(
        """
sources:
  - &source
    id: fonte
    name: Fonte
    publisher: ICMBio
    category: teste
    allowed_domains: [www.gov.br]
    start_urls: [https://www.gov.br/a]
  - <<: *source
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError):
        load_sources(config)


def test_rejects_unknown_source_filter() -> None:
    project_root = Path(__file__).parents[2]

    with pytest.raises(ConfigurationError, match="fonte não cadastrada"):
        load_sources(project_root / "config" / "sources.yaml", "inexistente")
