from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import pytest

import fauna_rag_scraper.cli as cli
from fauna_rag_scraper.chunking.models import ChunkingManifest, ChunkingRun
from fauna_rag_scraper.extraction.models import ExtractedPage, ExtractionManifest
from pdf_fixtures import (
    DOCUMENT_ID,
    MemoryArtifactStorage,
    download_manifest,
    extraction_manifest,
)


def _extraction(document_id: str = DOCUMENT_ID) -> ExtractionManifest:
    download = download_manifest(b"%PDF-test").model_copy(
        update={
            "document_id": document_id,
            "storage_uri": f"s3://test-bucket/raw/pdfs/{document_id}/" + "a" * 64 + ".pdf",
            "sha256": "a" * 64,
        }
    )
    page = ExtractedPage(
        document_id=document_id,
        document_sha256=download.sha256,
        pdf_page_index=0,
        page_number=1,
        text="texto",
        character_count=5,
        extraction_status="ok",
    )
    return extraction_manifest(download, [page])


def _chunking(extraction: ExtractionManifest) -> ChunkingManifest:
    instant = datetime(2026, 8, 2, tzinfo=UTC)
    return ChunkingManifest(
        source_id=extraction.source_id,
        document_id=extraction.document_id,
        document_sha256=extraction.document_sha256,
        title=extraction.title,
        source_url=extraction.pdf_url,
        extraction_version=extraction.extraction_version,
        extraction_status=extraction.status,
        pages_storage_provider=extraction.pages_storage_provider,
        pages_storage_uri=extraction.pages_storage_uri,
        pages_sha256=extraction.pages_sha256,
        pages_content_length=extraction.pages_content_length,
        target_tokens=800,
        max_tokens=900,
        overlap_tokens=120,
        status="completed",
        total_pages=1,
        chunked_pages=1,
        skipped_pages=0,
        chunk_count=1,
        chunks_storage_provider="s3",
        chunks_storage_uri=f"s3://test-bucket/processed/chunks/{extraction.document_id}/chunks.jsonl",
        chunks_sha256="b" * 64,
        chunks_content_length=100,
        started_at=instant,
        completed_at=instant,
    )


class FakeChunkingService:
    fail: ClassVar[bool] = False
    seen_ids: ClassVar[list[str]] = []
    seen_force: ClassVar[bool] = False

    def __init__(self, **_: object) -> None:
        pass

    async def run(
        self,
        manifests: list[ExtractionManifest],
        *,
        force: bool = False,
    ) -> ChunkingRun:
        type(self).seen_ids = [manifest.document_id for manifest in manifests]
        type(self).seen_force = force
        if self.fail:
            return ChunkingRun((), len(manifests), 0, 0, 0, len(manifests), 0, 0, 0, 0)
        chunked = tuple(_chunking(manifest) for manifest in manifests)
        return ChunkingRun(
            manifests=chunked,
            attempted_count=len(manifests),
            chunked_count=len(manifests),
            resumed_count=0,
            unchanged_count=0,
            failed_count=0,
            chunk_count=len(manifests),
            chunked_pages=len(manifests),
            skipped_pages=0,
            resumed_pages=0,
        )


def _install(
    monkeypatch: pytest.MonkeyPatch,
    extractions: list[ExtractionManifest],
) -> None:
    monkeypatch.setenv("STORAGE_BUCKET", "test-bucket")
    monkeypatch.setattr(cli, "read_extraction_manifests", lambda _path: extractions)
    download = download_manifest(b"%PDF-test")
    monkeypatch.setattr(
        cli,
        "create_artifact_storage",
        lambda _settings: MemoryArtifactStorage(download, b"%PDF-test"),
    )
    monkeypatch.setattr(cli, "ChunkingService", FakeChunkingService)


def test_chunk_cli_filters_merges_snapshot_and_passes_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _extraction()
    other = _extraction("fonte-fedcba9876543210")
    _install(monkeypatch, [selected, other])
    previous = _chunking(other)
    monkeypatch.setattr(
        cli,
        "read_chunking_manifests",
        lambda _path, *, missing_ok: [previous],
    )
    written: list[tuple[Path, tuple[ChunkingManifest, ...]]] = []
    monkeypatch.setattr(
        cli,
        "write_models_atomic",
        lambda path, models: written.append((path, tuple(models))),
    )
    output = tmp_path / "chunked.jsonl"

    result = cli.main(
        [
            "chunk",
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
    assert FakeChunkingService.seen_ids == [selected.document_id]
    assert FakeChunkingService.seen_force
    assert written[0][0] == output
    assert {item.document_id for item in written[0][1]} == {
        selected.document_id,
        other.document_id,
    }


def test_chunk_cli_does_not_replace_snapshot_when_document_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _extraction()
    _install(monkeypatch, [selected])
    FakeChunkingService.fail = True
    monkeypatch.setattr(
        cli,
        "write_models_atomic",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not write")),
    )
    try:
        result = cli.main(["chunk", "--input", "unused.jsonl"])
    finally:
        FakeChunkingService.fail = False

    assert result == 1
