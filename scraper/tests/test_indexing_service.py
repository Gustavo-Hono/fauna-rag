from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import faiss
import pytest

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.indexing.models import KnowledgeIndexManifest, define_corpus
from fauna_rag_scraper.indexing.service import KnowledgeIndexService
from fauna_rag_scraper.logging import configure_logging
from pdf_fixtures import (
    MemoryArtifactStorage,
    embedded_chunks_payload,
    indexing_input,
    text_chunks_payload,
)


class FailOnceUploadStorage(MemoryArtifactStorage):
    def __init__(self, *args, fail_at: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fail_at = fail_at
        self.upload_calls = 0

    async def upload_artifact(self, **kwargs):
        self.upload_calls += 1
        if self.upload_calls == self.fail_at:
            raise OSError("publicação interrompida")
        return await super().upload_artifact(**kwargs)


def _settings(tmp_path: Path) -> ScraperSettings:
    return ScraperSettings.model_construct(
        storage_processed_prefix="processed",
        storage_knowledge_index_prefix="indexes/knowledge",
        indexing_cache_directory=tmp_path / "index-cache",
        index_build_batch_size=2,
    )


def _input(tmp_path: Path, *, count: int = 3):
    del tmp_path
    texts = tuple(f"chunk {index}" for index in range(count))
    vectors = tuple((1.0, float(index + 1), float(index % 2)) for index in range(count))
    download, _chunking, manifest, chunks, embedded = indexing_input(
        texts=texts,
        vectors=vectors,
    )
    storage = MemoryArtifactStorage(download, b"pdf")
    storage.seed_artifact(_chunks_key(manifest), text_chunks_payload(chunks))
    storage.seed_artifact(_embeddings_key(manifest), embedded_chunks_payload(embedded))
    return manifest, storage


def _chunks_key(manifest) -> str:
    return (
        f"processed/chunks/{manifest.document_id}/{manifest.document_sha256}/"
        f"{manifest.extraction_version}/{manifest.chunking_version}/chunks.jsonl"
    )


def _embeddings_key(manifest) -> str:
    return (
        f"processed/embeddings/{manifest.document_id}/{manifest.document_sha256}/"
        f"{manifest.extraction_version}/{manifest.chunking_version}/"
        f"{manifest.embedding_version}/{manifest.embedding_model}/embeddings.jsonl"
    )


def _output_keys(manifests) -> tuple[str, str, str, str, str]:
    _ordered, _documents, _sha256, corpus = define_corpus(list(manifests))
    prefix = f"indexes/knowledge/versions/{corpus}/knowledge-v1"
    return (
        f"{prefix}/knowledge.index",
        f"{prefix}/chunks.jsonl",
        f"{prefix}/vector-map.jsonl",
        f"{prefix}/manifest.json",
        "indexes/knowledge/latest.json",
    )


def test_builds_publishes_latest_last_and_is_unchanged(tmp_path: Path) -> None:
    manifest, storage = _input(tmp_path)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    first = asyncio.run(service.run([manifest]))
    uploads_after_first = len(storage.uploads)
    downloads_after_first = storage.artifact_download_count
    second = asyncio.run(service.run([manifest]))
    index_key, chunks_key, map_key, manifest_key, latest_key = _output_keys([manifest])

    assert first.built and not first.failed
    assert first.manifest is not None
    assert first.manifest.chunk_count == 3
    assert [key for key, _overwrite in storage.uploads[:5]] == [
        index_key,
        chunks_key,
        map_key,
        manifest_key,
        latest_key,
    ]
    assert [overwrite for _key, overwrite in storage.uploads[:5]] == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert second.unchanged and not second.built
    assert len(storage.uploads) == uploads_after_first
    assert storage.artifact_download_count == downloads_after_first + 1
    assert (
        KnowledgeIndexManifest.model_validate_json(storage.objects[manifest_key]) == first.manifest
    )
    assert KnowledgeIndexManifest.model_validate_json(storage.objects[latest_key]) == first.manifest
    local_index = _settings(tmp_path).indexing_cache_directory / "downloaded.index"
    local_index.write_bytes(storage.objects[index_key])
    assert int(faiss.read_index(str(local_index)).ntotal) == 3


def test_force_rebuild_converges_and_reuses_original_manifest(tmp_path: Path) -> None:
    manifest, storage = _input(tmp_path, count=2)
    instant = datetime(2026, 8, 12, 12, tzinfo=UTC)
    times = iter((instant, instant + timedelta(hours=1)))
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
        now=lambda: next(times),
    )

    first = asyncio.run(service.run([manifest]))
    downloads_after_first = storage.artifact_download_count
    forced = asyncio.run(service.run([manifest], force=True))

    assert first.manifest is not None and forced.manifest is not None
    assert forced.built and forced.manifest == first.manifest
    assert forced.manifest.created_at == instant
    assert storage.artifact_download_count == downloads_after_first + 1
    assert [overwrite for _key, overwrite in storage.uploads[5:]] == [False, False, False]


def test_rejects_divergent_or_invalid_versioned_manifest(tmp_path: Path) -> None:
    manifest, storage = _input(tmp_path, count=1)
    settings = _settings(tmp_path)
    service = KnowledgeIndexService(
        settings=settings,
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([manifest]))
    assert first.manifest is not None
    _index_key, _chunks_key_out, _map_key, version_key, _latest_key = _output_keys([manifest])

    divergent_artifact = first.manifest.chunks_artifact.model_copy(update={"sha256": "f" * 64})
    divergent = first.manifest.model_copy(update={"chunks_artifact": divergent_artifact})
    storage.objects[version_key] = (divergent.model_dump_json() + "\n").encode()
    result = asyncio.run(service.run([manifest], force=True))
    assert result.failed
    assert result.error_code == "KnowledgeIndexIntegrityError"

    storage.objects[version_key] = b"{"
    invalid = asyncio.run(service.run([manifest], force=True))
    assert invalid.failed
    assert invalid.error_code == "KnowledgeIndexIntegrityError"


def test_rejects_remote_index_hash_divergence_on_unchanged_run(tmp_path: Path) -> None:
    manifest, storage = _input(tmp_path, count=1)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([manifest]))
    assert first.manifest is not None
    index_key, _chunks_key_out, _map_key, _version_key, _latest_key = _output_keys([manifest])
    storage.objects[index_key] = b"corrupt"
    storage.sha256s[index_key] = "f" * 64

    result = asyncio.run(service.run([manifest]))

    assert result.failed
    assert result.error_code == "KnowledgeIndexIntegrityError"


def test_orders_multiple_documents_and_rejects_mixed_dimensions(tmp_path: Path) -> None:
    first_download, _first_chunking, first, first_chunks, first_vectors = indexing_input(
        document_id="fonte-bbbbbbbbbbbbbbbb",
        vectors=((1.0, 0.0, 0.0),),
    )
    _second_download, _second_chunking, second, second_chunks, second_vectors = indexing_input(
        document_id="fonte-aaaaaaaaaaaaaaaa",
        vectors=((0.0, 1.0, 0.0),),
    )
    storage = MemoryArtifactStorage(first_download, b"pdf")
    for manifest, chunks, vectors in (
        (first, first_chunks, first_vectors),
        (second, second_chunks, second_vectors),
    ):
        storage.seed_artifact(_chunks_key(manifest), text_chunks_payload(chunks))
        storage.seed_artifact(_embeddings_key(manifest), embedded_chunks_payload(vectors))
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    result = asyncio.run(service.run([first, second]))

    assert result.manifest is not None
    assert [item.document_id for item in result.manifest.documents] == [
        second.document_id,
        first.document_id,
    ]
    _index_key, chunks_key, map_key, _manifest_key, _latest_key = _output_keys([first, second])
    consolidated = [json.loads(line) for line in storage.objects[chunks_key].splitlines()]
    mappings = [json.loads(line) for line in storage.objects[map_key].splitlines()]
    assert [item["document_id"] for item in consolidated] == [
        second.document_id,
        first.document_id,
    ]
    assert [item["vector_index"] for item in mappings] == [0, 1]
    assert [item["chunk_id"] for item in mappings] == [item["chunk_id"] for item in consolidated]
    mixed = second.model_copy(update={"embedding_dimensions": 2})
    failed = asyncio.run(service.run([first, mixed]))
    assert failed.failed
    assert failed.error_code == "ValueError"


def test_empty_corpus_fails_without_touching_storage(tmp_path: Path) -> None:
    manifest, storage = _input(tmp_path)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    result = asyncio.run(service.run([]))

    assert result.failed and result.error_code == "ValueError"
    assert storage.uploads == []
    assert storage.objects[_chunks_key(manifest)]


@pytest.mark.parametrize("artifact_position", [0, 1, 2])
def test_unchanged_run_rejects_each_missing_remote_artifact(
    tmp_path: Path,
    artifact_position: int,
) -> None:
    manifest, storage = _input(tmp_path)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([manifest]))
    assert first.manifest is not None
    key = _output_keys([manifest])[artifact_position]
    storage.objects.pop(key)

    result = asyncio.run(service.run([manifest]))

    assert result.failed
    assert result.error_code == "KnowledgeIndexIntegrityError"


@pytest.mark.parametrize("artifact_position", [0, 1, 2])
def test_unchanged_run_rejects_each_remote_artifact_hash_divergence(
    tmp_path: Path,
    artifact_position: int,
) -> None:
    manifest, storage = _input(tmp_path)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([manifest]))
    assert first.manifest is not None
    key = _output_keys([manifest])[artifact_position]
    storage.sha256s[key] = "f" * 64

    result = asyncio.run(service.run([manifest]))

    assert result.failed
    assert result.error_code == "KnowledgeIndexIntegrityError"


def test_rejects_corrupt_faiss_even_when_remote_metadata_is_self_consistent(
    tmp_path: Path,
) -> None:
    manifest, storage = _input(tmp_path)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([manifest]))
    assert first.manifest is not None
    index_key, _chunks_key_out, _map_key, version_key, latest_key = _output_keys([manifest])
    corrupt = b"not-a-faiss-index"
    corrupt_sha256 = hashlib.sha256(corrupt).hexdigest()
    corrupt_artifact = first.manifest.index_artifact.model_copy(
        update={"sha256": corrupt_sha256, "content_length": len(corrupt)}
    )
    corrupt_manifest = first.manifest.model_copy(update={"index_artifact": corrupt_artifact})
    storage.objects[index_key] = corrupt
    storage.sha256s[index_key] = corrupt_sha256
    storage.objects[version_key] = (corrupt_manifest.model_dump_json() + "\n").encode()
    storage.objects[latest_key] = storage.objects[version_key]

    result = asyncio.run(service.run([manifest]))

    assert result.failed
    assert result.error_code == "IndexBuildError"


def test_missing_latest_is_repaired_without_rebuilding(tmp_path: Path) -> None:
    manifest, storage = _input(tmp_path)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([manifest]))
    assert first.manifest is not None
    latest_key = _output_keys([manifest])[-1]
    storage.objects.pop(latest_key)
    uploads_before = len(storage.uploads)

    repaired = asyncio.run(service.run([manifest]))

    assert repaired.unchanged and not repaired.built
    assert storage.uploads[uploads_before:] == [(latest_key, True)]
    assert KnowledgeIndexManifest.model_validate_json(storage.objects[latest_key]) == first.manifest


def test_stale_latest_is_repaired_to_the_requested_existing_corpus(tmp_path: Path) -> None:
    manifest, storage = _input(tmp_path)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([manifest]))
    assert first.manifest is not None
    latest_key = _output_keys([manifest])[-1]
    stale = first.manifest.model_copy(
        update={
            "corpus_version": "corpus-ffffffffffffffff",
            "corpus_sha256": "f" * 64,
        }
    )
    storage.objects[latest_key] = (stale.model_dump_json() + "\n").encode()
    uploads_before = len(storage.uploads)

    repaired = asyncio.run(service.run([manifest]))

    assert repaired.unchanged
    assert storage.uploads[uploads_before:] == [(latest_key, True)]
    assert KnowledgeIndexManifest.model_validate_json(storage.objects[latest_key]) == first.manifest


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4, 5])
def test_interrupted_publication_converges_safely_on_retry(
    tmp_path: Path,
    fail_at: int,
) -> None:
    manifest, initial_storage = _input(tmp_path)
    storage = FailOnceUploadStorage(initial_storage.manifest, b"pdf", fail_at=fail_at)
    storage.seed_artifact(_chunks_key(manifest), initial_storage.objects[_chunks_key(manifest)])
    storage.seed_artifact(
        _embeddings_key(manifest), initial_storage.objects[_embeddings_key(manifest)]
    )
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    interrupted = asyncio.run(service.run([manifest]))
    retried = asyncio.run(service.run([manifest]))
    index_key, chunks_key, map_key, manifest_key, latest_key = _output_keys([manifest])

    assert interrupted.failed and interrupted.error_code == "OSError"
    assert retried.manifest is not None and not retried.failed
    assert all(key in storage.objects for key in (index_key, chunks_key, map_key, manifest_key))
    assert latest_key in storage.objects
    assert storage.uploads[-1] == (latest_key, True)
    assert all(not overwrite for key, overwrite in storage.uploads if key != latest_key)


@pytest.mark.parametrize("artifact_position", [0, 1, 2])
def test_immutable_artifact_collision_never_updates_latest(
    tmp_path: Path,
    artifact_position: int,
) -> None:
    manifest, storage = _input(tmp_path)
    index_key, chunks_key, map_key, _manifest_key, latest_key = _output_keys([manifest])
    colliding_key = (index_key, chunks_key, map_key)[artifact_position]
    storage.seed_artifact(colliding_key, b"different immutable content")
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    result = asyncio.run(service.run([manifest]))

    assert result.failed and result.error_code == "RuntimeError"
    assert latest_key not in storage.objects
    assert storage.objects[colliding_key] == b"different immutable content"


def test_force_removes_only_build_outputs_and_preserves_valid_input_cache(
    tmp_path: Path,
) -> None:
    manifest, storage = _input(tmp_path, count=2)
    settings = _settings(tmp_path)
    service = KnowledgeIndexService(
        settings=settings,
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([manifest]))
    assert first.manifest is not None
    input_directory = service._cache.input_directory(manifest)
    cached = {path.name: path.read_bytes() for path in input_directory.iterdir() if path.is_file()}
    downloads_before = storage.artifact_download_count

    forced = asyncio.run(service.run([manifest], force=True))

    assert forced.built and forced.manifest == first.manifest
    assert storage.artifact_download_count == downloads_before + 1
    assert {
        path.name: path.read_bytes() for path in input_directory.iterdir() if path.is_file()
    } == cached


def test_custom_index_version_isolated_in_its_own_immutable_prefix(tmp_path: Path) -> None:
    manifest, storage = _input(tmp_path)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
        index_version="knowledge-v2",
    )

    result = asyncio.run(service.run([manifest]))

    assert result.manifest is not None
    assert result.manifest.index_version == "knowledge-v2"
    versioned = [key for key, overwrite in storage.uploads if not overwrite]
    assert versioned
    assert all("/knowledge-v2/" in key for key in versioned)


def test_cancellation_propagates_and_does_not_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, storage = _input(tmp_path)

    def cancelled_build(**_kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr("fauna_rag_scraper.indexing.service.build_index", cancelled_build)
    service = KnowledgeIndexService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(service.run([manifest]))

    assert storage.uploads == []
