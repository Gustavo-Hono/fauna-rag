from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from fauna_rag_scraper.chunking.models import ChunkingManifest
from fauna_rag_scraper.embeddings.cache import (
    ChunksCacheError,
    EmbeddingInputCache,
    validate_chunks,
)
from fauna_rag_scraper.extraction.models import ExtractedPage
from fauna_rag_scraper.logging import configure_logging
from fauna_rag_scraper.storage.base import StoredArtifact
from pdf_fixtures import (
    DOCUMENT_ID,
    MemoryArtifactStorage,
    chunking_manifest,
    download_manifest,
    extraction_manifest,
    text_chunk,
    text_chunks_payload,
)


class InterruptedArtifactStorage(MemoryArtifactStorage):
    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        del key
        destination.write_bytes(b"partial")
        raise OSError("download interrompido")


def _input() -> tuple[ChunkingManifest, bytes, str, MemoryArtifactStorage]:
    download = download_manifest(b"%PDF-test")
    page = ExtractedPage(
        document_id=DOCUMENT_ID,
        document_sha256=download.sha256,
        pdf_page_index=0,
        page_number=1,
        text="Panthera onca",
        character_count=len("Panthera onca"),
        extraction_status="ok",
    )
    extraction = extraction_manifest(download, [page])
    chunks = [text_chunk(download.sha256, 0, "Panthera onca")]
    payload = text_chunks_payload(chunks)
    manifest = chunking_manifest(extraction, chunks)
    key = f"processed/chunks/{DOCUMENT_ID}/{download.sha256}/v1/v1/chunks.jsonl"
    storage = MemoryArtifactStorage(download, b"%PDF-test")
    storage.seed_artifact(key, payload)
    return manifest, payload, key, storage


def test_downloads_validates_and_reuses_chunks_cache(tmp_path: Path) -> None:
    manifest, payload, key, storage = _input()
    cache = EmbeddingInputCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    first, first_hit = asyncio.run(cache.materialize(manifest, key=key))
    second, second_hit = asyncio.run(cache.materialize(manifest, key=key))

    assert first == second
    assert not first_hit
    assert second_hit
    assert first.read_bytes() == payload
    assert storage.artifact_download_count == 1
    assert list(first.parent.glob("*.part.*")) == []


def test_replaces_invalid_cache_and_removes_interrupted_temporary(tmp_path: Path) -> None:
    manifest, payload, key, storage = _input()
    cache = EmbeddingInputCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    destination = cache.chunks_path(manifest)
    destination.parent.mkdir(parents=True)
    destination.write_text("corrompido", encoding="utf-8")

    materialized, hit = asyncio.run(cache.materialize(manifest, key=key))

    assert not hit
    assert materialized.read_bytes() == payload
    with pytest.raises(ChunksCacheError):
        validate_chunks(tmp_path / "missing.jsonl", manifest)

    interrupted = InterruptedArtifactStorage(storage.manifest, b"%PDF-test")
    interrupted_cache = EmbeddingInputCache(
        root=tmp_path / "interrupted",
        storage=interrupted,
        logger=configure_logging("CRITICAL"),
    )
    with pytest.raises(OSError, match="interrompido"):
        asyncio.run(interrupted_cache.materialize(manifest, key=key))
    interrupted_destination = interrupted_cache.chunks_path(manifest)
    assert not interrupted_destination.exists()
    assert list(interrupted_destination.parent.glob("*.part.*")) == []


@pytest.mark.parametrize("field", ["provider", "uri", "size", "sha256"])
def test_rejects_remote_chunks_metadata_divergence(tmp_path: Path, field: str) -> None:
    manifest, _payload, key, storage = _input()
    original = storage.download_artifact

    async def divergent(key: str, destination: Path) -> StoredArtifact:
        stored = await original(key, destination)
        return StoredArtifact(
            provider="gcs" if field == "provider" else stored.provider,
            key=stored.key,
            uri="s3://test-bucket/unexpected" if field == "uri" else stored.uri,
            size=stored.size + 1 if field == "size" else stored.size,
            sha256="f" * 64 if field == "sha256" else stored.sha256,
            version_token=stored.version_token,
            etag=stored.etag,
            content_type=stored.content_type,
        )

    storage.download_artifact = divergent  # type: ignore[method-assign]
    cache = EmbeddingInputCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    with pytest.raises(ChunksCacheError, match="remoto diverge"):
        asyncio.run(cache.materialize(manifest, key=key))
    assert not cache.chunks_path(manifest).exists()
    assert list(cache.chunks_path(manifest).parent.glob("*.part.*")) == []
