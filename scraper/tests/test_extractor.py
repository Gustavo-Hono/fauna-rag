from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fauna_rag_scraper.discovery.extractor import (
    detect_block_reason,
    extract_documents,
    extract_probe_candidates,
    requires_javascript,
)
from fauna_rag_scraper.models import SourceConfig

PAGE_URL = "https://www.gov.br/icmbio/publicacoes/livro-vermelho/pagina"


def _read(fixture_dir: Path, name: str) -> str:
    return (fixture_dir / name).read_text(encoding="utf-8")


def test_extracts_normalizes_and_deduplicates_documents(
    fixture_dir: Path,
    source: SourceConfig,
) -> None:
    discovered_at = datetime(2026, 7, 11, tzinfo=UTC)
    html = _read(fixture_dir, "icmbio_page.html")

    documents = extract_documents(
        html=html,
        page_url=PAGE_URL,
        source=source,
        discovered_at=discovered_at,
    )

    assert len(documents) == 4
    assert documents[0].title == "Volume II Mamíferos"
    assert documents[0].volume == "mamiferos"
    assert documents[0].pdf_url.endswith("/icmbio/publicacoes/livro_vermelho_2018_vol2.pdf")
    assert documents[1].pdf_url == "https://www.gov.br/icmbio/docs/VOLUME_III_AVES.PDF"
    assert documents[2].volume == "repteis"
    assert documents[3].title == "Volume V Anfíbios"
    assert all(document.discovered_at == discovered_at for document in documents)


def test_document_ids_are_deterministic(fixture_dir: Path, source: SourceConfig) -> None:
    html = _read(fixture_dir, "rendered.html")
    first = extract_documents(
        html=html,
        page_url=PAGE_URL,
        source=source,
        discovered_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    second = extract_documents(
        html=html,
        page_url=PAGE_URL,
        source=source,
        discovered_at=datetime(2026, 2, 1, tzinfo=UTC),
    )

    assert first[0].document_id == second[0].document_id


def test_selects_and_accepts_verified_ambiguous_pdf(source: SourceConfig) -> None:
    html = """
    <a href="/icmbio/download?id=123">Baixar relatório em PDF</a>
    <a href="/icmbio/pagina">Página comum</a>
    """
    candidates = extract_probe_candidates(
        html=html,
        page_url=PAGE_URL,
        source=source,
    )

    assert candidates == ["https://www.gov.br/icmbio/download?id=123"]

    documents = extract_documents(
        html=html,
        page_url=PAGE_URL,
        source=source,
        discovered_at=datetime(2026, 7, 11, tzinfo=UTC),
        verified_pdf_urls={candidates[0]: "https://www.gov.br/icmbio/files/relatorio?id=123"},
    )

    assert len(documents) == 1
    assert documents[0].pdf_url == "https://www.gov.br/icmbio/files/relatorio?id=123"


def test_volume_inference_requires_a_complete_group_name(source: SourceConfig) -> None:
    documents = extract_documents(
        html='<a href="/icmbio/chaves.pdf">Manual de chaves taxonômicas</a>',
        page_url=PAGE_URL,
        source=source,
        discovered_at=datetime(2026, 7, 11, tzinfo=UTC),
    )

    assert documents[0].volume is None


def test_javascript_detection_is_conservative(fixture_dir: Path) -> None:
    assert requires_javascript(_read(fixture_dir, "js_shell.html"))
    assert not requires_javascript(_read(fixture_dir, "no_documents.html"))


def test_detects_captcha(fixture_dir: Path) -> None:
    assert detect_block_reason(_read(fixture_dir, "captcha.html")) == "captcha"
