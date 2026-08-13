from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from fauna_rag_scraper.indexing.cache import (
    IndexInputCache,
    IndexInputCacheError,
    inspect_file,
    validate_file,
)
from fauna_rag_scraper.logging import configure_logging
from fauna_rag_scraper.storage.base import StoredArtifact
from pdf_fixtures import (
    MemoryArtifactStorage,
    embedded_chunks_payload,
    indexing_input,
    text_chunks_payload,
)


def _keys(manifest) -> tuple[str, str]:
    chunks = (
        f"processed/chunks/{manifest.document_id}/{manifest.document_sha256}/v1/v1/chunks.jsonl"
    )
    embeddings = (
        f"processed/embeddings/{manifest.document_id}/{manifest.document_sha256}/"
        "v1/v1/v1/text-multilingual-embedding-002/embeddings.jsonl"
    )
    return chunks, embeddings


class InterruptedStorage(MemoryArtifactStorage):
    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        del key
        destination.write_bytes(b"partial")
        raise OSError("download interrompido")


class MetadataDivergenceStorage(MemoryArtifactStorage):
    def __init__(self, *args, target_key: str, field: str, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.target_key = target_key
        self.field = field

    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        stored = await super().download_artifact(key, destination)
        if key != self.target_key:
            return stored
        replacements = {
            "provider": "gcs",
            "uri": "s3://wrong-bucket/wrong-object",
            "size": stored.size + 1,
            "sha256": "f" * 64,
        }
        return replace(stored, **{self.field: replacements[self.field]})


class CancelledStorage(MemoryArtifactStorage):
    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        del key
        destination.write_bytes(b"partial")
        raise asyncio.CancelledError


def test_downloads_validates_and_reuses_both_inputs(tmp_path: Path) -> None:
    download, _chunking, manifest, chunks, embedded = indexing_input()
    storage = MemoryArtifactStorage(download, b"pdf")
    chunks_key, embeddings_key = _keys(manifest)
    storage.seed_artifact(chunks_key, text_chunks_payload(chunks))
    storage.seed_artifact(embeddings_key, embedded_chunks_payload(embedded))
    cache = IndexInputCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    first = asyncio.run(
        cache.materialize(manifest, chunks_key=chunks_key, embeddings_key=embeddings_key)
    )
    second = asyncio.run(
        cache.materialize(manifest, chunks_key=chunks_key, embeddings_key=embeddings_key)
    )

    assert first.cache_hits == 0
    assert second.cache_hits == 2
    assert storage.artifact_download_count == 2
    assert first.chunks.read_bytes() == text_chunks_payload(chunks)
    assert first.embeddings.read_bytes() == embedded_chunks_payload(embedded)
    assert list(first.chunks.parent.glob("*.part.*")) == []


def test_replaces_invalid_cache_and_cleans_interrupted_temporary(tmp_path: Path) -> None:
    download, _chunking, manifest, chunks, embedded = indexing_input()
    chunks_key, embeddings_key = _keys(manifest)
    storage = MemoryArtifactStorage(download, b"pdf")
    storage.seed_artifact(chunks_key, text_chunks_payload(chunks))
    storage.seed_artifact(embeddings_key, embedded_chunks_payload(embedded))
    cache = IndexInputCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    destination = cache.input_directory(manifest) / "source-chunks.jsonl"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"corrupt")

    result = asyncio.run(
        cache.materialize(manifest, chunks_key=chunks_key, embeddings_key=embeddings_key)
    )
    assert result.chunks.read_bytes() == text_chunks_payload(chunks)

    interrupted = InterruptedStorage(download, b"pdf")
    interrupted_cache = IndexInputCache(
        root=tmp_path / "interrupted",
        storage=interrupted,
        logger=configure_logging("CRITICAL"),
    )
    with pytest.raises(OSError, match="interrompido"):
        asyncio.run(
            interrupted_cache.materialize(
                manifest,
                chunks_key=chunks_key,
                embeddings_key=embeddings_key,
            )
        )
    directory = interrupted_cache.input_directory(manifest)
    assert list(directory.glob("*.part.*")) == []


def test_rejects_remote_metadata_divergence(tmp_path: Path) -> None:
    download, _chunking, manifest, chunks, embedded = indexing_input()
    chunks_key, embeddings_key = _keys(manifest)
    storage = MemoryArtifactStorage(download, b"pdf")
    storage.seed_artifact(chunks_key, text_chunks_payload(chunks))
    storage.seed_artifact(embeddings_key, embedded_chunks_payload(embedded))
    storage.sha256s[chunks_key] = "f" * 64
    cache = IndexInputCache(
        root=tmp_path,
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    with pytest.raises(IndexInputCacheError, match="remoto diverge"):
        asyncio.run(
            cache.materialize(manifest, chunks_key=chunks_key, embeddings_key=embeddings_key)
        )


@pytest.mark.parametrize("target", ["chunks", "embeddings"])
@pytest.mark.parametrize("field", ["provider", "uri", "size", "sha256"])
def test_validates_all_remote_metadata_for_both_inputs(
    tmp_path: Path,
    target: str,
    field: str,
) -> None:
    download, _chunking, manifest, chunks, embedded = indexing_input()
    chunks_key, embeddings_key = _keys(manifest)
    target_key = chunks_key if target == "chunks" else embeddings_key
    storage = MetadataDivergenceStorage(
        download,
        b"pdf",
        target_key=target_key,
        field=field,
    )
    storage.seed_artifact(chunks_key, text_chunks_payload(chunks))
    storage.seed_artifact(embeddings_key, embedded_chunks_payload(embedded))
    cache = IndexInputCache(
        root=tmp_path,
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    with pytest.raises(IndexInputCacheError, match=f"{target} remoto diverge"):
        asyncio.run(
            cache.materialize(manifest, chunks_key=chunks_key, embeddings_key=embeddings_key)
        )

    directory = cache.input_directory(manifest)
    assert list(directory.glob("*.part.*")) == []
    if target == "embeddings":
        assert (directory / "source-chunks.jsonl").read_bytes() == text_chunks_payload(chunks)


def test_invalid_one_input_does_not_redownload_the_other_valid_cache(tmp_path: Path) -> None:
    download, _chunking, manifest, chunks, embedded = indexing_input()
    chunks_key, embeddings_key = _keys(manifest)
    storage = MemoryArtifactStorage(download, b"pdf")
    storage.seed_artifact(chunks_key, text_chunks_payload(chunks))
    storage.seed_artifact(embeddings_key, embedded_chunks_payload(embedded))
    cache = IndexInputCache(
        root=tmp_path,
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(
        cache.materialize(manifest, chunks_key=chunks_key, embeddings_key=embeddings_key)
    )
    first.embeddings.write_bytes(b"corrupt")

    second = asyncio.run(
        cache.materialize(manifest, chunks_key=chunks_key, embeddings_key=embeddings_key)
    )

    assert second.cache_hits == 1
    assert storage.artifact_download_count == 3
    assert second.chunks == first.chunks
    assert second.embeddings.read_bytes() == embedded_chunks_payload(embedded)


def test_cancellation_removes_partial_download(tmp_path: Path) -> None:
    download, _chunking, manifest, _chunks, _embedded = indexing_input()
    chunks_key, embeddings_key = _keys(manifest)
    cache = IndexInputCache(
        root=tmp_path,
        storage=CancelledStorage(download, b"pdf"),
        logger=configure_logging("CRITICAL"),
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            cache.materialize(manifest, chunks_key=chunks_key, embeddings_key=embeddings_key)
        )

    assert list(cache.input_directory(manifest).glob("*.part.*")) == []


def test_file_validation_rejects_missing_empty_hash_and_size(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(IndexInputCacheError, match="ler"):
        inspect_file(missing)

    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    with pytest.raises(IndexInputCacheError, match="vazio"):
        inspect_file(empty)

    valid = tmp_path / "valid.jsonl"
    valid.write_bytes(b"{}\n")
    info = inspect_file(valid)
    assert validate_file(valid, sha256=info.sha256, content_length=info.content_length) == info
    with pytest.raises(IndexInputCacheError, match="hash ou tamanho"):
        validate_file(valid, sha256="f" * 64, content_length=info.content_length)
    with pytest.raises(IndexInputCacheError, match="hash ou tamanho"):
        validate_file(valid, sha256=info.sha256, content_length=info.content_length + 1)


def test_cache_identity_separates_document_hash_versions_and_model(tmp_path: Path) -> None:
    download, _chunking, manifest, _chunks, _embedded = indexing_input()
    cache = IndexInputCache(
        root=tmp_path,
        storage=MemoryArtifactStorage(download, b"pdf"),
        logger=configure_logging("CRITICAL"),
    )
    base = cache.input_directory(manifest)
    variants = (
        manifest.model_copy(update={"document_id": "fonte-outro"}),
        manifest.model_copy(update={"document_sha256": "f" * 64}),
        manifest.model_copy(update={"extraction_version": "v2"}),
        manifest.model_copy(update={"chunking_version": "v2"}),
        manifest.model_copy(update={"embedding_version": "v2"}),
        manifest.model_copy(update={"embedding_model": "outro-modelo"}),
    )

    assert all(cache.input_directory(item) != base for item in variants)
