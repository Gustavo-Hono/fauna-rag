from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fauna_rag_scraper.downloading.io import (
    InputDataError,
    read_discovered_documents,
    read_download_manifests,
)
from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.identity import document_id_for
from fauna_rag_scraper.models import DiscoveredDocument


def _document() -> DiscoveredDocument:
    pdf_url = "https://www.gov.br/icmbio/documento.pdf"
    return DiscoveredDocument(
        schema_version=1,
        document_id=document_id_for("fonte", pdf_url),
        source_id="fonte",
        title="Documento",
        publisher="ICMBio",
        source_page_url="https://www.gov.br/icmbio/pagina",
        pdf_url=pdf_url,
        anchor_text="Documento",
        category="teste",
        volume=None,
        discovered_at=datetime(2026, 7, 11, tzinfo=UTC),
    )


def test_reads_jsonl_and_deduplicates_identical_lines(tmp_path: Path) -> None:
    path = tmp_path / "discovered.jsonl"
    payload = _document().model_dump_json()
    path.write_text(f"{payload}\n{payload}\n", encoding="utf-8")

    documents = read_discovered_documents(path)

    assert documents == [_document()]


def test_rejects_conflicting_document_id(tmp_path: Path) -> None:
    path = tmp_path / "discovered.jsonl"
    first = _document()
    second = first.model_copy(update={"title": "Outro documento"})
    path.write_text(
        f"{first.model_dump_json()}\n{second.model_dump_json()}\n",
        encoding="utf-8",
    )

    with pytest.raises(InputDataError, match="document_id conflitante"):
        read_discovered_documents(path)


def test_rejects_document_id_that_does_not_match_pdf_url(tmp_path: Path) -> None:
    path = tmp_path / "discovered.jsonl"
    invalid = _document().model_copy(update={"pdf_url": "https://www.gov.br/icmbio/outro.pdf"})
    path.write_text(f"{invalid.model_dump_json()}\n", encoding="utf-8")

    with pytest.raises(InputDataError, match="não corresponde"):
        read_discovered_documents(path)


def test_rejects_old_schema_without_source_id(tmp_path: Path) -> None:
    path = tmp_path / "discovered.jsonl"
    path.write_text('{"document_id":"antigo"}\n', encoding="utf-8")

    with pytest.raises(InputDataError, match="linha 1"):
        read_discovered_documents(path)


def _manifest() -> DownloadManifest:
    document = _document()
    return DownloadManifest(
        schema_version=2,
        document_id=document.document_id,
        source_id=document.source_id,
        title=document.title,
        publisher=document.publisher,
        source_page_url=document.source_page_url,
        pdf_url=document.pdf_url,
        resolved_pdf_url=document.pdf_url,
        category=document.category,
        volume=None,
        storage_provider="gcs",
        storage_uri=f"gs://bucket/raw/pdfs/{document.document_id}/{'a' * 64}.pdf",
        storage_version_token="1",
        storage_etag="gcs-etag",
        storage_crc32c="AAAAAA==",
        sha256="a" * 64,
        content_length=9,
        etag=None,
        last_modified=None,
        downloaded_at=document.discovered_at,
        discovered_at=document.discovered_at,
    )


def test_read_download_manifests_allows_missing_snapshot(tmp_path: Path) -> None:
    assert (
        read_download_manifests(
            tmp_path / "missing.jsonl",
            missing_ok=True,
        )
        == []
    )


def test_read_download_manifests_validates_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "manifests.jsonl"
    manifest = _manifest()
    payload = manifest.model_dump_json()
    path.write_text(f"{payload}\n{payload}\n", encoding="utf-8")

    assert read_download_manifests(path) == [manifest]

    conflicting = manifest.model_copy(update={"storage_version_token": "2"})
    path.write_text(
        f"{payload}\n{conflicting.model_dump_json()}\n",
        encoding="utf-8",
    )
    with pytest.raises(InputDataError, match="manifesto conflitante"):
        read_download_manifests(path)


def test_read_download_manifests_migrates_legacy_gcs_v1(tmp_path: Path) -> None:
    path = tmp_path / "legacy-manifests.jsonl"
    expected = _manifest()
    legacy = expected.model_dump(mode="json")
    legacy["schema_version"] = 1
    legacy["gcs_uri"] = legacy.pop("storage_uri")
    legacy["gcs_generation"] = int(legacy.pop("storage_version_token"))
    legacy["gcs_etag"] = legacy.pop("storage_etag")
    legacy["gcs_crc32c"] = legacy.pop("storage_crc32c")
    legacy.pop("storage_provider")
    path.write_text(json.dumps(legacy) + "\n", encoding="utf-8")

    manifests = read_download_manifests(path)

    assert manifests == [expected]
    assert manifests[0].schema_version == 2
    assert manifests[0].storage_provider == "gcs"
    assert manifests[0].storage_version_token == "1"
