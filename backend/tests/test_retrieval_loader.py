from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from fauna_rag_api.retrieval.loader import KnowledgeIndexLoader, KnowledgeLoadError
from fauna_rag_scraper.indexing.models import KnowledgeIndexManifest
from fauna_rag_scraper.logging import configure_logging
from fauna_rag_scraper.storage.base import StoredArtifact

from .helpers import (
    MemoryArtifactStorage,
    publish_test_index,
    replace_manifest_artifact,
)


def _loader(tmp_path: Path, storage: MemoryArtifactStorage) -> KnowledgeIndexLoader:
    return KnowledgeIndexLoader(
        storage=storage,
        cache_directory=tmp_path / "cache",
        storage_prefix="indexes/knowledge",
        logger=configure_logging("CRITICAL"),
    )


class InterruptedStorage(MemoryArtifactStorage):
    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        del key
        destination.write_bytes(b"partial")
        raise OSError("download interrupted")


class CancelledStorage(MemoryArtifactStorage):
    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        del key
        destination.write_bytes(b"partial")
        raise asyncio.CancelledError


class DivergentMetadataStorage(MemoryArtifactStorage):
    def __init__(self, *, field: str) -> None:
        super().__init__()
        self.field = field

    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        stored = await super().download_artifact(key, destination)
        changes = {
            "provider": "gcs",
            "uri": "s3://other/wrong",
            "sha256": "f" * 64,
            "size": stored.size + 1,
        }
        return replace(stored, **{self.field: changes[self.field]})


def test_loads_validated_runtime_and_reuses_all_local_artifacts(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    first_loader = _loader(tmp_path, storage)

    first = asyncio.run(first_loader.load())
    downloads = storage.download_count
    second = asyncio.run(_loader(tmp_path, storage).load())

    assert first_loader.runtime == first
    assert first.manifest == published.manifest
    assert first.cache_hits == 0
    assert second.cache_hits == 3
    assert storage.download_count == downloads
    assert first.chunks == published.chunks
    assert [item.vector_index for item in first.vector_map] == [0, 1, 2]
    assert int(first.index.ntotal) == published.manifest.chunk_count


def test_invalid_local_cache_is_replaced_without_redownloading_valid_siblings(
    tmp_path: Path,
) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    runtime = asyncio.run(_loader(tmp_path, storage).load())
    cache = tmp_path / "cache" / published.manifest.corpus_version / "knowledge-v1"
    (cache / "chunks.jsonl").write_bytes(b"corrupt")
    downloads = storage.download_count

    repaired = asyncio.run(_loader(tmp_path, storage).load())

    assert repaired.cache_hits == 2
    assert storage.download_count == downloads + 1
    assert repaired.chunks == runtime.chunks
    assert list(cache.glob(".*.part.*")) == []


def test_rejects_missing_invalid_or_unsupported_latest(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    with pytest.raises(KnowledgeLoadError, match="não existe"):
        asyncio.run(_loader(tmp_path, storage).load())

    storage.seed("indexes/knowledge/latest.json", b"{")
    with pytest.raises(KnowledgeLoadError, match="inválido"):
        asyncio.run(_loader(tmp_path, storage).load())

    published = publish_test_index(tmp_path / "unsupported", storage)
    unsupported = published.manifest.model_copy(update={"index_version": "knowledge-v2"})
    storage.seed(
        published.keys[-1],
        (unsupported.model_dump_json() + "\n").encode(),
    )
    with pytest.raises(KnowledgeLoadError, match="não é suportada"):
        asyncio.run(_loader(tmp_path, storage).load())


@pytest.mark.parametrize("field", ["provider", "uri", "sha256", "size"])
def test_rejects_every_remote_metadata_divergence(tmp_path: Path, field: str) -> None:
    original = MemoryArtifactStorage()
    published = publish_test_index(tmp_path / "source", original)
    storage = DivergentMetadataStorage(field=field)
    for key, payload in original.objects.items():
        storage.seed(key, payload, content_type=original.content_types[key])

    with pytest.raises(KnowledgeLoadError, match="metadados remotos"):
        asyncio.run(_loader(tmp_path, storage).load())

    cache = tmp_path / "cache" / published.manifest.corpus_version / "knowledge-v1"
    assert list(cache.glob(".*.part.*")) == []


@pytest.mark.parametrize("storage_type", [InterruptedStorage, CancelledStorage])
def test_interruption_and_cancellation_remove_partial_files(
    tmp_path: Path,
    storage_type: type[MemoryArtifactStorage],
) -> None:
    source = MemoryArtifactStorage()
    published = publish_test_index(tmp_path / "source", source)
    storage = storage_type()
    for key, payload in source.objects.items():
        storage.seed(key, payload, content_type=source.content_types[key])

    expected_error = asyncio.CancelledError if storage_type is CancelledStorage else OSError
    with pytest.raises(expected_error):
        asyncio.run(_loader(tmp_path, storage).load())

    cache = tmp_path / "cache" / published.manifest.corpus_version / "knowledge-v1"
    assert list(cache.glob(".*.part.*")) == []


@pytest.mark.parametrize(
    ("kind", "mutator", "message"),
    [
        (
            "chunks",
            lambda records: [records[0] | {"text_sha256": "f" * 64}, *records[1:]],
            "text_sha256",
        ),
        (
            "chunks",
            lambda records: [records[0] | {"chunk_index": 2}, *records[1:]],
            "identidade ou ordem",
        ),
        (
            "map",
            lambda records: [records[0] | {"vector_index": 1}, *records[1:]],
            "não corresponde",
        ),
        (
            "map",
            lambda records: [records[0] | {"chunk_id": "outro-chunk"}, *records[1:]],
            "não corresponde",
        ),
    ],
)
def test_rejects_self_consistent_hash_with_misaligned_metadata(
    tmp_path: Path,
    kind: str,
    mutator,
    message: str,
) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    key = published.keys[1 if kind == "chunks" else 2]
    records = [json.loads(line) for line in storage.objects[key].splitlines()]
    payload = b"".join(
        json.dumps(record, ensure_ascii=False).encode() + b"\n" for record in mutator(records)
    )
    replace_manifest_artifact(storage, published, kind=kind, payload=payload)

    with pytest.raises(KnowledgeLoadError, match=message):
        asyncio.run(_loader(tmp_path, storage).load())


@pytest.mark.parametrize("kind", ["chunks", "map"])
def test_rejects_different_metadata_line_counts(tmp_path: Path, kind: str) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    key = published.keys[1 if kind == "chunks" else 2]
    payload = b"\n".join(storage.objects[key].splitlines()[:-1]) + b"\n"
    replace_manifest_artifact(storage, published, kind=kind, payload=payload)

    with pytest.raises(KnowledgeLoadError, match="contagens diferentes"):
        asyncio.run(_loader(tmp_path, storage).load())


@pytest.mark.parametrize("kind", ["chunks", "map"])
def test_rejects_non_utf8_metadata(tmp_path: Path, kind: str) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    replace_manifest_artifact(storage, published, kind=kind, payload=b"\xff\n")

    with pytest.raises(KnowledgeLoadError, match="UTF-8"):
        asyncio.run(_loader(tmp_path, storage).load())


def test_rejects_corrupt_faiss_with_self_consistent_manifest(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    replace_manifest_artifact(storage, published, kind="index", payload=b"not-faiss")

    with pytest.raises(KnowledgeLoadError, match="não pôde ser carregado"):
        asyncio.run(_loader(tmp_path, storage).load())


def test_failed_reload_preserves_previous_valid_runtime(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    loader = _loader(tmp_path, storage)
    valid = asyncio.run(loader.load())
    invalid = published.manifest.model_copy(update={"index_version": "knowledge-v2"})
    storage.seed(published.keys[-1], (invalid.model_dump_json() + "\n").encode())

    with pytest.raises(KnowledgeLoadError):
        asyncio.run(loader.load())

    assert loader.runtime is valid


def test_manifest_payload_remains_strictly_validated(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    payload = published.manifest.model_dump(mode="json")
    payload["unexpected"] = True
    storage.seed(published.keys[-1], (json.dumps(payload) + "\n").encode())

    with pytest.raises(KnowledgeLoadError, match="inválido"):
        asyncio.run(_loader(tmp_path, storage).load())

    assert KnowledgeIndexManifest.model_validate(published.manifest) == published.manifest


@pytest.mark.parametrize(
    "update",
    [
        {"corpus_sha256": "f" * 64},
        {"corpus_version": "corpus-ffffffffffffffff"},
        {"embedding_model": "outro-modelo"},
        {"embedding_dimensions": 2},
        {"embedding_version": "v2"},
        {"chunking_version": "v2"},
    ],
)
def test_rejects_tampered_canonical_corpus_identity(
    tmp_path: Path,
    update: dict[str, object],
) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    tampered = published.manifest.model_copy(update=update)
    storage.seed(published.keys[-1], (tampered.model_dump_json() + "\n").encode())

    with pytest.raises(KnowledgeLoadError, match="identidade canônica"):
        asyncio.run(_loader(tmp_path, storage).load())


@pytest.mark.parametrize("field", ["embedding_version", "chunking_version"])
def test_rejects_document_version_incompatible_with_global_manifest(
    tmp_path: Path,
    field: str,
) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    document = published.manifest.documents[0].model_copy(update={field: "v2"})
    tampered = published.manifest.model_copy(update={"documents": (document,)})
    storage.seed(published.keys[-1], (tampered.model_dump_json() + "\n").encode())

    with pytest.raises(KnowledgeLoadError, match="identidade canônica"):
        asyncio.run(_loader(tmp_path, storage).load())


@pytest.mark.parametrize("artifact_position", [0, 1, 2])
def test_rejects_each_missing_remote_artifact(
    tmp_path: Path,
    artifact_position: int,
) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    storage.objects.pop(published.keys[artifact_position])

    with pytest.raises(RuntimeError, match="missing"):
        asyncio.run(_loader(tmp_path, storage).load())

    cache = tmp_path / "cache" / published.manifest.corpus_version / "knowledge-v1"
    assert list(cache.glob(".*.part.*")) == []


@pytest.mark.parametrize("kind", ["chunks", "map"])
@pytest.mark.parametrize("payload", [b"\n", b"{\n", b"null\n"])
def test_rejects_blank_or_invalid_metadata_records(
    tmp_path: Path,
    kind: str,
    payload: bytes,
) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    replace_manifest_artifact(storage, published, kind=kind, payload=payload)

    with pytest.raises(KnowledgeLoadError, match=r"vazio|inválido"):
        asyncio.run(_loader(tmp_path, storage).load())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("document_id", "fonte-outro"),
        ("document_sha256", "f" * 64),
        ("title", "Outro título"),
        ("source_url", "https://example.test/outro.pdf"),
        ("extraction_version", "v2"),
        ("chunking_version", "v2"),
    ],
)
def test_rejects_each_chunk_identity_divergence_from_manifest(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    records = [json.loads(line) for line in storage.objects[published.keys[1]].splitlines()]
    records[0][field] = value
    payload = b"".join(
        json.dumps(record, ensure_ascii=False).encode() + b"\n" for record in records
    )
    replace_manifest_artifact(storage, published, kind="chunks", payload=payload)

    with pytest.raises(KnowledgeLoadError, match="identidade ou ordem"):
        asyncio.run(_loader(tmp_path, storage).load())
