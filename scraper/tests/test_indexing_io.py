from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fauna_rag_scraper.downloading.io import InputDataError
from fauna_rag_scraper.indexing.io import (
    read_knowledge_index_manifest,
    write_knowledge_index_manifest,
)
from fauna_rag_scraper.indexing.models import (
    IndexArtifact,
    KnowledgeIndexManifest,
    define_corpus,
)
from pdf_fixtures import indexing_input


def _manifest() -> KnowledgeIndexManifest:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()
    _ordered, documents, corpus_sha256, corpus_version = define_corpus([embedding])
    artifact = IndexArtifact(
        storage_provider="s3",
        storage_uri="s3://test-bucket/indexes/knowledge/artifact",
        sha256="a" * 64,
        content_length=10,
    )
    return KnowledgeIndexManifest(
        corpus_version=corpus_version,
        corpus_sha256=corpus_sha256,
        embedding_provider=embedding.embedding_provider,
        embedding_model=embedding.embedding_model,
        embedding_dimensions=embedding.embedding_dimensions,
        embedding_task_type=embedding.embedding_task_type,
        embedding_version=embedding.embedding_version,
        chunking_version=embedding.chunking_version,
        document_count=1,
        chunk_count=embedding.chunk_count,
        documents=documents,
        index_artifact=artifact,
        chunks_artifact=artifact,
        vector_map_artifact=artifact,
        created_at=datetime(2026, 8, 12, tzinfo=UTC),
    )


def test_writes_and_reads_atomic_index_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "knowledge-index.json"
    expected = _manifest()

    write_knowledge_index_manifest(path, expected)

    assert read_knowledge_index_manifest(path) == expected
    assert path.read_bytes().endswith(b"\n")


def test_missing_and_invalid_index_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"
    assert read_knowledge_index_manifest(path, missing_ok=True) is None
    with pytest.raises(InputDataError, match="não foi possível ler"):
        read_knowledge_index_manifest(path)

    path.write_text("{", encoding="utf-8")
    with pytest.raises(InputDataError, match="inválido"):
        read_knowledge_index_manifest(path)


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "null",
        "[]",
        "{}",
        '{"unexpected": true}',
        _manifest().model_dump_json() + " trailing",
    ],
)
def test_rejects_semantically_invalid_index_snapshots(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "knowledge-index.json"
    path.write_text(payload, encoding="utf-8")

    with pytest.raises(InputDataError, match="inválido"):
        read_knowledge_index_manifest(path)


def test_rejects_non_utf8_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "knowledge-index.json"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(InputDataError, match="não foi possível ler"):
        read_knowledge_index_manifest(path)


def test_write_replaces_previous_snapshot_without_leaving_temporary(tmp_path: Path) -> None:
    path = tmp_path / "knowledge-index.json"
    path.write_text("stale", encoding="utf-8")
    expected = _manifest()

    write_knowledge_index_manifest(path, expected)

    assert read_knowledge_index_manifest(path) == expected
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []
