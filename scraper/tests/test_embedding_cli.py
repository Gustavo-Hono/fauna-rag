from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import pytest

import fauna_rag_scraper.cli as cli
from fauna_rag_scraper.chunking.models import ChunkingManifest
from fauna_rag_scraper.embeddings.models import EmbeddingManifest, EmbeddingRun
from fauna_rag_scraper.extraction.models import ExtractedPage
from pdf_fixtures import (
    DOCUMENT_ID,
    MemoryArtifactStorage,
    chunking_manifest,
    download_manifest,
    extraction_manifest,
    text_chunk,
)


def _chunking(document_id: str = DOCUMENT_ID) -> ChunkingManifest:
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
    extraction = extraction_manifest(download, [page])
    return chunking_manifest(
        extraction,
        [text_chunk(download.sha256, 0, "texto", document_id=document_id)],
    )


def _embedding(chunking: ChunkingManifest) -> EmbeddingManifest:
    instant = datetime(2026, 8, 12, tzinfo=UTC)
    return EmbeddingManifest(
        source_id=chunking.source_id,
        document_id=chunking.document_id,
        document_sha256=chunking.document_sha256,
        title=chunking.title,
        source_url=chunking.source_url,
        extraction_version=chunking.extraction_version,
        chunking_version=chunking.chunking_version,
        chunking_status=chunking.status,
        chunks_storage_provider=chunking.chunks_storage_provider,
        chunks_storage_uri=chunking.chunks_storage_uri,
        chunks_sha256=chunking.chunks_sha256,
        chunks_content_length=chunking.chunks_content_length,
        chunk_count=1,
        embedding_model="text-multilingual-embedding-002",
        embedding_dimensions=768,
        batch_size=5,
        embedded_chunks=1,
        request_count=1,
        input_token_count=1,
        input_character_count=5,
        embeddings_storage_provider="s3",
        embeddings_storage_uri=(
            f"s3://test-bucket/processed/embeddings/{chunking.document_id}/embeddings.jsonl"
        ),
        embeddings_sha256="b" * 64,
        embeddings_content_length=100,
        started_at=instant,
        completed_at=instant,
    )


class FakeEmbeddingService:
    fail: ClassVar[bool] = False
    seen_ids: ClassVar[list[str]] = []
    seen_force: ClassVar[bool] = False

    def __init__(self, **_: object) -> None:
        pass

    async def run(
        self,
        manifests: list[ChunkingManifest],
        *,
        force: bool = False,
    ) -> EmbeddingRun:
        type(self).seen_ids = [manifest.document_id for manifest in manifests]
        type(self).seen_force = force
        if self.fail:
            return EmbeddingRun((), len(manifests), 0, 0, 0, len(manifests), 0, 0, 0, 0, 0)
        embedded = tuple(_embedding(manifest) for manifest in manifests)
        return EmbeddingRun(
            manifests=embedded,
            attempted_count=len(manifests),
            embedded_count=len(manifests),
            resumed_count=0,
            unchanged_count=0,
            failed_count=0,
            embedded_chunks=len(manifests),
            resumed_chunks=0,
            request_count=len(manifests),
            input_token_count=len(manifests),
            input_character_count=5 * len(manifests),
        )


def _install(
    monkeypatch: pytest.MonkeyPatch,
    manifests: list[ChunkingManifest],
) -> None:
    monkeypatch.setenv("STORAGE_BUCKET", "test-bucket")
    monkeypatch.setattr(cli, "read_chunking_manifests", lambda _path: manifests)
    download = download_manifest(b"%PDF-test")
    monkeypatch.setattr(
        cli,
        "create_artifact_storage",
        lambda _settings: MemoryArtifactStorage(download, b"%PDF-test"),
    )
    monkeypatch.setattr(cli, "EmbeddingService", FakeEmbeddingService)


def test_embed_cli_filters_merges_snapshot_and_passes_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _chunking()
    other = _chunking("fonte-fedcba9876543210")
    _install(monkeypatch, [selected, other])
    previous = _embedding(other)
    monkeypatch.setattr(
        cli,
        "read_embedding_manifests",
        lambda _path, *, missing_ok: [previous],
    )
    written: list[tuple[Path, tuple[EmbeddingManifest, ...]]] = []
    monkeypatch.setattr(
        cli,
        "write_models_atomic",
        lambda path, models: written.append((path, tuple(models))),
    )
    output = tmp_path / "embedded.jsonl"

    result = cli.main(
        [
            "embed",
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
    assert FakeEmbeddingService.seen_ids == [selected.document_id]
    assert FakeEmbeddingService.seen_force
    assert written[0][0] == output
    assert {item.document_id for item in written[0][1]} == {
        selected.document_id,
        other.document_id,
    }


def test_embed_cli_does_not_replace_snapshot_when_document_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _chunking()
    _install(monkeypatch, [selected])
    FakeEmbeddingService.fail = True
    monkeypatch.setattr(
        cli,
        "write_models_atomic",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not write")),
    )
    try:
        result = cli.main(["embed", "--input", "unused.jsonl"])
    finally:
        FakeEmbeddingService.fail = False

    assert result == 1
