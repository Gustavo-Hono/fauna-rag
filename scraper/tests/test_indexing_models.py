from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from fauna_rag_scraper.embeddings.models import EmbeddingManifest
from fauna_rag_scraper.indexing.models import (
    IndexArtifact,
    IndexDocument,
    KnowledgeIndexManifest,
    VectorMapEntry,
    define_corpus,
    same_index_artifact,
)
from pdf_fixtures import indexing_input


def _manifest(embedding: EmbeddingManifest) -> KnowledgeIndexManifest:
    ordered, documents, corpus_sha256, corpus_version = define_corpus([embedding])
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
        document_count=1,
        chunk_count=source.chunk_count,
        documents=documents,
        index_artifact=artifact,
        chunks_artifact=artifact,
        vector_map_artifact=artifact,
        created_at=datetime(2026, 8, 12, tzinfo=UTC),
    )


def test_corpus_identity_is_deterministic_and_orders_documents() -> None:
    _download_a, _chunking_a, embedding_a, _chunks_a, _vectors_a = indexing_input(
        document_id="fonte-bbbbbbbbbbbbbbbb"
    )
    _download_b, _chunking_b, embedding_b, _chunks_b, _vectors_b = indexing_input(
        document_id="fonte-aaaaaaaaaaaaaaaa"
    )

    first = define_corpus([embedding_a, embedding_b])
    second = define_corpus([embedding_b, embedding_a])

    assert first[2:] == second[2:]
    assert [item.document_id for item in first[0]] == [
        "fonte-aaaaaaaaaaaaaaaa",
        "fonte-bbbbbbbbbbbbbbbb",
    ]
    assert first[3] == f"corpus-{first[2][:16]}"


def test_index_document_copies_the_complete_immutable_input_identity() -> None:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()

    document = IndexDocument.from_embedding_manifest(embedding)

    for field in IndexDocument.model_fields:
        assert getattr(document, field) == getattr(embedding, field)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_provider", "future_provider"),
        ("embedding_model", "another-model"),
        ("embedding_dimensions", 2),
        ("embedding_task_type", "FUTURE_TASK"),
        ("embedding_version", "v2"),
        ("chunking_version", "v2"),
    ],
)
def test_corpus_rejects_every_incompatible_global_contract(
    field: str,
    value: object,
) -> None:
    _download_a, _chunking_a, first, _chunks_a, _vectors_a = indexing_input(
        document_id="fonte-aaaaaaaaaaaaaaaa"
    )
    _download_b, _chunking_b, second, _chunks_b, _vectors_b = indexing_input(
        document_id="fonte-bbbbbbbbbbbbbbbb"
    )
    second = second.model_copy(update={field: value})

    with pytest.raises(ValueError, match="incompatíveis"):
        define_corpus([first, second])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("title", "Título alterado"),
        ("source_url", "https://example.test/other.pdf"),
        ("extraction_version", "v2"),
        ("chunks_storage_uri", "s3://test-bucket/other-chunks.jsonl"),
        ("chunks_sha256", "b" * 64),
        ("chunks_content_length", 999),
        ("embeddings_storage_uri", "s3://test-bucket/other-embeddings.jsonl"),
        ("embeddings_sha256", "c" * 64),
        ("embeddings_content_length", 999),
    ],
)
def test_corpus_fingerprint_covers_each_document_artifact_identity(
    field: str,
    value: object,
) -> None:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()
    original = define_corpus([embedding])
    changed = define_corpus([embedding.model_copy(update={field: value})])

    assert changed[2] != original[2]
    assert changed[3] != original[3]


def test_corpus_rejects_empty_and_duplicate_document_sets() -> None:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()

    with pytest.raises(ValueError, match="vazio"):
        define_corpus([])
    with pytest.raises(ValueError, match="duplicado"):
        define_corpus([embedding, embedding])


@pytest.mark.parametrize(
    "update",
    [
        {"document_count": 2},
        {"chunk_count": 2},
        {"documents": ()},
    ],
)
def test_knowledge_manifest_rejects_inconsistent_counts(update: dict[str, object]) -> None:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()
    payload = _manifest(embedding).model_dump(mode="json")
    payload.update(update)

    with pytest.raises(ValidationError):
        KnowledgeIndexManifest.model_validate(payload)


def test_knowledge_manifest_requires_sorted_unique_documents() -> None:
    _download_a, _chunking_a, first, _chunks_a, _vectors_a = indexing_input(
        document_id="fonte-aaaaaaaaaaaaaaaa"
    )
    _download_b, _chunking_b, second, _chunks_b, _vectors_b = indexing_input(
        document_id="fonte-bbbbbbbbbbbbbbbb"
    )
    ordered, documents, corpus_sha256, corpus_version = define_corpus([first, second])
    source = ordered[0]
    base = _manifest(first)
    payload = base.model_dump(mode="json") | {
        "corpus_version": corpus_version,
        "corpus_sha256": corpus_sha256,
        "document_count": 2,
        "chunk_count": 2,
        "documents": [item.model_dump(mode="json") for item in reversed(documents)],
        "embedding_model": source.embedding_model,
    }

    with pytest.raises(ValidationError, match="ordenado"):
        KnowledgeIndexManifest.model_validate(payload)

    payload["documents"] = [documents[0].model_dump(mode="json")] * 2
    with pytest.raises(ValidationError, match="duplicatas"):
        KnowledgeIndexManifest.model_validate(payload)


def test_versioned_manifest_convergence_ignores_only_timestamp() -> None:
    _download, _chunking, embedding, _chunks, _vectors = indexing_input()
    existing = _manifest(embedding)
    later = existing.model_copy(update={"created_at": existing.created_at + timedelta(hours=1)})

    assert same_index_artifact(existing, later)

    for requested in (
        later.model_copy(update={"corpus_sha256": "f" * 64}),
        later.model_copy(update={"chunk_count": later.chunk_count + 1}),
        later.model_copy(
            update={"index_artifact": later.index_artifact.model_copy(update={"sha256": "f" * 64})}
        ),
    ):
        assert not same_index_artifact(existing, requested)


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (
            VectorMapEntry,
            {
                "vector_index": -1,
                "chunk_id": "chunk-1",
                "chunk_index": 0,
                "document_id": "documento",
                "document_sha256": "a" * 64,
                "text_sha256": "b" * 64,
            },
        ),
        (
            IndexArtifact,
            {
                "storage_provider": "s3",
                "storage_uri": "s3://bucket/index",
                "sha256": "a" * 64,
                "content_length": 0,
            },
        ),
    ],
)
def test_persisted_index_models_reject_invalid_boundaries(
    model: type[VectorMapEntry] | type[IndexArtifact],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(payload)
