from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import pytest

import fauna_rag_scraper.cli as cli
from fauna_rag_scraper.embeddings.models import EmbeddingManifest
from fauna_rag_scraper.indexing.models import (
    IndexArtifact,
    KnowledgeIndexManifest,
    KnowledgeIndexRun,
    define_corpus,
)
from pdf_fixtures import MemoryArtifactStorage, indexing_input


def _knowledge_manifest(embeddings: list[EmbeddingManifest]) -> KnowledgeIndexManifest:
    ordered, documents, corpus_sha256, corpus_version = define_corpus(embeddings)
    source = ordered[0]
    artifact = IndexArtifact(
        storage_provider="s3",
        storage_uri="s3://test-bucket/indexes/knowledge/artifact",
        sha256="a" * 64,
        content_length=10,
    )
    return KnowledgeIndexManifest(
        corpus_version=corpus_version,
        corpus_sha256=corpus_sha256,
        embedding_provider=source.embedding_provider,
        embedding_model=source.embedding_model,
        embedding_dimensions=source.embedding_dimensions,
        embedding_task_type=source.embedding_task_type,
        embedding_version=source.embedding_version,
        chunking_version=source.chunking_version,
        document_count=len(documents),
        chunk_count=sum(item.chunk_count for item in documents),
        documents=documents,
        index_artifact=artifact,
        chunks_artifact=artifact,
        vector_map_artifact=artifact,
        created_at=datetime(2026, 8, 12, tzinfo=UTC),
    )


class FakeIndexService:
    fail: ClassVar[bool] = False
    unchanged: ClassVar[bool] = False
    seen_ids: ClassVar[list[str]] = []
    seen_force: ClassVar[bool] = False

    def __init__(self, **_: object) -> None:
        pass

    async def run(
        self,
        manifests: list[EmbeddingManifest],
        *,
        force: bool = False,
    ) -> KnowledgeIndexRun:
        type(self).seen_ids = [item.document_id for item in manifests]
        type(self).seen_force = force
        if self.fail:
            return KnowledgeIndexRun(None, False, False, True, "failure")
        return KnowledgeIndexRun(
            _knowledge_manifest(manifests),
            built=not self.unchanged,
            unchanged=self.unchanged,
            failed=False,
        )


def _install(monkeypatch: pytest.MonkeyPatch, manifests: list[EmbeddingManifest]) -> None:
    monkeypatch.setenv("STORAGE_BUCKET", "test-bucket")
    monkeypatch.setattr(cli, "read_embedding_manifests", lambda _path: manifests)
    download, _chunking, _embedding, _chunks, _vectors = indexing_input()
    monkeypatch.setattr(
        cli,
        "create_artifact_storage",
        lambda _settings: MemoryArtifactStorage(download, b"pdf"),
    )
    monkeypatch.setattr(cli, "KnowledgeIndexService", FakeIndexService)


def test_index_cli_filters_writes_snapshot_and_passes_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _download_a, _chunking_a, selected, _chunks_a, _vectors_a = indexing_input()
    _download_b, _chunking_b, other, _chunks_b, _vectors_b = indexing_input(
        document_id="fonte-fedcba9876543210"
    )
    _install(monkeypatch, [selected, other])
    written: list[tuple[Path, KnowledgeIndexManifest]] = []
    monkeypatch.setattr(
        cli,
        "write_knowledge_index_manifest",
        lambda path, manifest: written.append((path, manifest)),
    )
    output = tmp_path / "knowledge.json"

    result = cli.main(
        [
            "index",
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
    assert FakeIndexService.seen_ids == [selected.document_id]
    assert FakeIndexService.seen_force
    assert written[0][0] == output
    assert written[0][1].document_count == 1


def test_index_cli_does_not_write_snapshot_when_build_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()
    _install(monkeypatch, [embedding])
    FakeIndexService.fail = True
    monkeypatch.setattr(
        cli,
        "write_knowledge_index_manifest",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not write")),
    )
    try:
        result = cli.main(["index", "--input", "unused.jsonl"])
    finally:
        FakeIndexService.fail = False

    assert result == 1


def test_index_parser_uses_pipeline_snapshot_defaults() -> None:
    args = cli.build_parser().parse_args(["index"])

    assert args.input == Path("data/manifests/documents-embedded.jsonl")
    assert args.output == Path("data/manifests/knowledge-index.json")
    assert args.document_ids is None
    assert args.force is False


def test_index_cli_processes_all_documents_in_snapshot_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _download_a, _chunking_a, first, _chunks_a, _vectors_a = indexing_input(
        document_id="fonte-bbbbbbbbbbbbbbbb"
    )
    _download_b, _chunking_b, second, _chunks_b, _vectors_b = indexing_input(
        document_id="fonte-aaaaaaaaaaaaaaaa"
    )
    _install(monkeypatch, [first, second])
    monkeypatch.setattr(cli, "write_knowledge_index_manifest", lambda *_args: None)

    result = cli.main(["index", "--output", str(tmp_path / "knowledge.json")])

    assert result == 0
    assert FakeIndexService.seen_ids == [first.document_id, second.document_id]


def test_index_cli_repeated_filters_select_each_document_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _download_a, _chunking_a, first, _chunks_a, _vectors_a = indexing_input()
    _download_b, _chunking_b, second, _chunks_b, _vectors_b = indexing_input(
        document_id="fonte-fedcba9876543210"
    )
    _install(monkeypatch, [first, second])
    monkeypatch.setattr(cli, "write_knowledge_index_manifest", lambda *_args: None)

    result = cli.main(
        [
            "index",
            "--output",
            str(tmp_path / "knowledge.json"),
            "--document-id",
            second.document_id,
            "--document-id",
            second.document_id,
        ]
    )

    assert result == 0
    assert FakeIndexService.seen_ids == [second.document_id]


def test_index_cli_rejects_unknown_document_before_creating_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()
    _install(monkeypatch, [embedding])
    FakeIndexService.seen_ids = ["sentinel"]
    monkeypatch.setattr(
        cli,
        "write_knowledge_index_manifest",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not write")),
    )

    result = cli.main(["index", "--document-id", "fonte-inexistente"])

    assert result == 1
    assert FakeIndexService.seen_ids == ["sentinel"]


def test_index_cli_writes_existing_manifest_for_unchanged_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()
    _install(monkeypatch, [embedding])
    written: list[KnowledgeIndexManifest] = []
    monkeypatch.setattr(
        cli,
        "write_knowledge_index_manifest",
        lambda _path, manifest: written.append(manifest),
    )
    FakeIndexService.unchanged = True
    try:
        result = cli.main(["index", "--output", str(tmp_path / "knowledge.json")])
    finally:
        FakeIndexService.unchanged = False

    assert result == 0
    assert written == [_knowledge_manifest([embedding])]
