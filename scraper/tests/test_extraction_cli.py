from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import pytest

import fauna_rag_scraper.cli as cli
from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.extraction.models import ExtractionManifest, ExtractionRun
from pdf_fixtures import MemoryArtifactStorage, download_manifest


def _extraction(download: DownloadManifest) -> ExtractionManifest:
    instant = datetime(2026, 8, 1, 12, tzinfo=UTC)
    return ExtractionManifest(
        source_id=download.source_id,
        document_id=download.document_id,
        document_sha256=download.sha256,
        title=download.title,
        publisher=download.publisher,
        source_page_url=download.source_page_url,
        pdf_url=download.pdf_url,
        pdf_storage_provider=download.storage_provider,
        pdf_storage_uri=download.storage_uri,
        pdf_storage_version_token=download.storage_version_token,
        pdf_storage_etag=download.storage_etag,
        pdf_storage_crc32c=download.storage_crc32c,
        pdf_content_length=download.content_length,
        status="completed",
        total_pages=1,
        successful_pages=1,
        empty_pages=0,
        failed_pages=0,
        pages_storage_provider="s3",
        pages_storage_uri=(
            f"s3://test-bucket/processed/pages/{download.document_id}/"
            f"{download.sha256}/v1/pages.jsonl"
        ),
        pages_sha256="b" * 64,
        pages_content_length=100,
        started_at=instant,
        completed_at=instant,
    )


class FakeExtractionService:
    fail: ClassVar[bool] = False
    seen_ids: ClassVar[list[str]] = []
    seen_force: ClassVar[bool] = False

    def __init__(self, **_: object) -> None:
        pass

    async def run(
        self,
        manifests: list[DownloadManifest],
        *,
        force: bool = False,
    ) -> ExtractionRun:
        type(self).seen_ids = [manifest.document_id for manifest in manifests]
        type(self).seen_force = force
        if self.fail:
            return ExtractionRun((), len(manifests), 0, 0, 0, len(manifests), 0, 0, 0, 0)
        extracted = tuple(_extraction(manifest) for manifest in manifests)
        return ExtractionRun(
            manifests=extracted,
            attempted_count=len(manifests),
            extracted_count=len(manifests),
            resumed_count=0,
            unchanged_count=0,
            failed_count=0,
            successful_pages=len(manifests),
            empty_pages=0,
            failed_pages=0,
            resumed_pages=0,
        )


def _install(
    monkeypatch: pytest.MonkeyPatch,
    downloads: list[DownloadManifest],
) -> None:
    monkeypatch.setenv("STORAGE_BUCKET", "test-bucket")
    monkeypatch.setattr(cli, "read_download_manifests", lambda _path: downloads)
    monkeypatch.setattr(
        cli,
        "create_artifact_storage",
        lambda _settings: MemoryArtifactStorage(downloads[0], b"%PDF-test"),
    )
    monkeypatch.setattr(cli, "ExtractionService", FakeExtractionService)


def test_extract_cli_filters_merges_snapshot_and_passes_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = download_manifest(b"%PDF-test")
    other = selected.model_copy(
        update={
            "document_id": "fonte-fedcba9876543210",
            "storage_uri": (
                f"s3://test-bucket/raw/pdfs/fonte-fedcba9876543210/{selected.sha256}.pdf"
            ),
        }
    )
    _install(monkeypatch, [selected, other])
    previous = _extraction(other)
    monkeypatch.setattr(
        cli,
        "read_extraction_manifests",
        lambda _path, *, missing_ok: [previous],
    )
    written: list[tuple[Path, tuple[ExtractionManifest, ...]]] = []
    monkeypatch.setattr(
        cli,
        "write_models_atomic",
        lambda path, models: written.append((path, tuple(models))),
    )
    output = tmp_path / "extracted.jsonl"

    result = cli.main(
        [
            "extract",
            "--input",
            "unused.jsonl",
            "--output",
            str(output),
            "--document-id",
            selected.document_id,
            "--force",
        ]
    )

    assert result == 0
    assert FakeExtractionService.seen_ids == [selected.document_id]
    assert FakeExtractionService.seen_force
    assert written[0][0] == output
    assert {item.document_id for item in written[0][1]} == {
        selected.document_id,
        other.document_id,
    }


def test_extract_cli_preserves_snapshot_when_document_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = download_manifest(b"%PDF-test")
    _install(monkeypatch, [selected])
    FakeExtractionService.fail = True
    monkeypatch.setattr(
        cli,
        "write_models_atomic",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not write")),
    )
    try:
        result = cli.main(["extract", "--input", "unused.jsonl"])
    finally:
        FakeExtractionService.fail = False

    assert result == 1


def test_extract_cli_rejects_unknown_document_before_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = download_manifest(b"%PDF-test")
    monkeypatch.setattr(cli, "read_download_manifests", lambda _path: [selected])
    monkeypatch.setattr(
        cli,
        "create_artifact_storage",
        lambda _settings: (_ for _ in ()).throw(AssertionError("must not create storage")),
    )

    result = cli.main(["extract", "--document-id", "fonte-fedcba9876543210"])

    assert result == 1
