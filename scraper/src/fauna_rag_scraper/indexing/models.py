"""Modelos persistidos pelo estágio de indexação FAISS."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from fauna_rag_scraper.embeddings.models import EmbeddingManifest

INDEX_VERSION = "knowledge-v1"
INDEX_METRIC = "cosine"
INDEX_TYPE = "IndexFlatIP"
_DOCUMENT_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$"
_SHA256_PATTERN = r"^[a-f0-9]{64}$"
_VERSION_PATTERN = r"^v[1-9][0-9]*$"
_INDEX_VERSION_PATTERN = r"^knowledge-v[1-9][0-9]*$"
_CORPUS_VERSION_PATTERN = r"^corpus-[a-f0-9]{16}$"
_MODEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._@-]*$"


class IndexDocument(BaseModel):
    """Identidade imutável de uma versão de documento incluída no corpus."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    title: Annotated[str, Field(min_length=1)]
    source_url: Annotated[str, Field(min_length=1)]
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunking_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    embedding_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunk_count: Annotated[int, Field(gt=0)]
    chunks_storage_provider: Literal["s3", "gcs"]
    chunks_storage_uri: Annotated[str, Field(min_length=1)]
    chunks_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    chunks_content_length: Annotated[int, Field(gt=0)]
    embeddings_storage_provider: Literal["s3", "gcs"]
    embeddings_storage_uri: Annotated[str, Field(min_length=1)]
    embeddings_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    embeddings_content_length: Annotated[int, Field(gt=0)]

    @classmethod
    def from_embedding_manifest(cls, manifest: EmbeddingManifest) -> IndexDocument:
        return cls(
            source_id=manifest.source_id,
            document_id=manifest.document_id,
            document_sha256=manifest.document_sha256,
            title=manifest.title,
            source_url=manifest.source_url,
            extraction_version=manifest.extraction_version,
            chunking_version=manifest.chunking_version,
            embedding_version=manifest.embedding_version,
            chunk_count=manifest.chunk_count,
            chunks_storage_provider=manifest.chunks_storage_provider,
            chunks_storage_uri=manifest.chunks_storage_uri,
            chunks_sha256=manifest.chunks_sha256,
            chunks_content_length=manifest.chunks_content_length,
            embeddings_storage_provider=manifest.embeddings_storage_provider,
            embeddings_storage_uri=manifest.embeddings_storage_uri,
            embeddings_sha256=manifest.embeddings_sha256,
            embeddings_content_length=manifest.embeddings_content_length,
        )


class VectorMapEntry(BaseModel):
    """Liga a posição sequencial do vetor ao chunk citável correspondente."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    vector_index: Annotated[int, Field(ge=0)]
    chunk_id: Annotated[str, Field(min_length=1, max_length=220)]
    chunk_index: Annotated[int, Field(ge=0)]
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    text_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]


class IndexArtifact(BaseModel):
    """Metadados suficientes para localizar e validar um artefato do índice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    storage_provider: Literal["s3", "gcs"]
    storage_uri: Annotated[str, Field(min_length=1)]
    sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    content_length: Annotated[int, Field(gt=0)]


class KnowledgeIndexManifest(BaseModel):
    """Manifesto versionado e completo de um índice de conhecimento."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    status: Literal["completed"] = "completed"
    index_version: Annotated[str, Field(pattern=_INDEX_VERSION_PATTERN)] = INDEX_VERSION
    corpus_version: Annotated[str, Field(pattern=_CORPUS_VERSION_PATTERN)]
    corpus_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    metric: Literal["cosine"] = INDEX_METRIC
    faiss_index_type: Literal["IndexFlatIP"] = INDEX_TYPE
    vectors_normalized: Literal[True] = True
    embedding_provider: Literal["vertex_ai"]
    embedding_model: Annotated[str, Field(pattern=_MODEL_PATTERN, max_length=128)]
    embedding_dimensions: Annotated[int, Field(ge=1, le=3072)]
    embedding_task_type: Literal["RETRIEVAL_DOCUMENT"]
    embedding_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunking_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    document_count: Annotated[int, Field(gt=0)]
    chunk_count: Annotated[int, Field(gt=0)]
    documents: Annotated[tuple[IndexDocument, ...], Field(min_length=1)]
    index_artifact: IndexArtifact
    chunks_artifact: IndexArtifact
    vector_map_artifact: IndexArtifact
    created_at: AwareDatetime

    @model_validator(mode="after")
    def validate_counts_and_order(self) -> KnowledgeIndexManifest:
        if len(self.documents) != self.document_count:
            raise ValueError("document_count diverge dos documentos")
        if sum(item.chunk_count for item in self.documents) != self.chunk_count:
            raise ValueError("chunk_count diverge dos documentos")
        identifiers = [item.document_id for item in self.documents]
        if identifiers != sorted(identifiers) or len(identifiers) != len(set(identifiers)):
            raise ValueError("documents deve estar ordenado e sem duplicatas")
        return self


def define_corpus(
    manifests: list[EmbeddingManifest],
) -> tuple[tuple[EmbeddingManifest, ...], tuple[IndexDocument, ...], str, str]:
    """Valida homogeneidade e deriva uma identidade estável para o corpus."""

    if not manifests:
        raise ValueError("o corpus não pode ser vazio")
    ordered = tuple(sorted(manifests, key=lambda item: item.document_id))
    document_ids = [item.document_id for item in ordered]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("o corpus contém document_id duplicado")

    first = ordered[0]
    homogeneous_fields = (
        "embedding_provider",
        "embedding_model",
        "embedding_dimensions",
        "embedding_task_type",
        "embedding_version",
        "chunking_version",
    )
    for manifest in ordered[1:]:
        if any(getattr(manifest, field) != getattr(first, field) for field in homogeneous_fields):
            raise ValueError("o corpus mistura modelos, dimensões ou versões incompatíveis")

    documents = tuple(IndexDocument.from_embedding_manifest(item) for item in ordered)
    corpus_sha256, corpus_version = corpus_identity(
        documents=documents,
        embedding_provider=first.embedding_provider,
        embedding_model=first.embedding_model,
        embedding_dimensions=first.embedding_dimensions,
        embedding_task_type=first.embedding_task_type,
        embedding_version=first.embedding_version,
        chunking_version=first.chunking_version,
    )
    return ordered, documents, corpus_sha256, corpus_version


def corpus_identity(
    *,
    documents: tuple[IndexDocument, ...],
    embedding_provider: str,
    embedding_model: str,
    embedding_dimensions: int,
    embedding_task_type: str,
    embedding_version: str,
    chunking_version: str,
) -> tuple[str, str]:
    """Recalcula a identidade canônica somente a partir do manifesto do índice."""

    canonical = json.dumps(
        {
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
            "embedding_dimensions": embedding_dimensions,
            "embedding_task_type": embedding_task_type,
            "embedding_version": embedding_version,
            "chunking_version": chunking_version,
            "documents": [item.model_dump(mode="json") for item in documents],
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    corpus_sha256 = hashlib.sha256(canonical).hexdigest()
    return corpus_sha256, f"corpus-{corpus_sha256[:16]}"


def same_index_artifact(
    existing: KnowledgeIndexManifest,
    requested: KnowledgeIndexManifest,
) -> bool:
    """Compara todo o conteúdo determinístico e ignora somente created_at."""

    existing_data = existing.model_dump(exclude={"created_at"})
    requested_data = requested.model_dump(exclude={"created_at"})
    return existing_data == requested_data


@dataclass(frozen=True, slots=True)
class KnowledgeIndexRun:
    manifest: KnowledgeIndexManifest | None
    built: bool
    unchanged: bool
    failed: bool
    error_code: str | None = None
