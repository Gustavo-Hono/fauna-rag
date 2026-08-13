"""Modelos persistidos pelo estágio de embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from fauna_rag_scraper.chunking.models import ChunkingManifest

EMBEDDING_VERSION = "v1"
EMBEDDING_PROVIDER = "vertex_ai"
EMBEDDING_TASK_TYPE = "RETRIEVAL_DOCUMENT"
_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,218}[a-z0-9])?$"
_DOCUMENT_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$"
_SHA256_PATTERN = r"^[a-f0-9]{64}$"
_VERSION_PATTERN = r"^v[1-9][0-9]*$"
_MODEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._@-]*$"


class EmbeddedChunk(BaseModel):
    """Vetor e identidade mínima de um chunk, sem duplicar seu texto."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    chunk_id: Annotated[str, Field(pattern=_ID_PATTERN, max_length=220)]
    chunk_index: Annotated[int, Field(ge=0)]
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    text_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    embedding: Annotated[tuple[float, ...], Field(min_length=1, max_length=3072)]
    embedding_dimensions: Annotated[int, Field(ge=1, le=3072)]
    embedding_provider: Literal["vertex_ai"] = EMBEDDING_PROVIDER
    embedding_model: Annotated[str, Field(pattern=_MODEL_PATTERN, max_length=128)]
    embedding_task_type: Literal["RETRIEVAL_DOCUMENT"] = EMBEDDING_TASK_TYPE
    token_count: Annotated[int, Field(ge=0)]
    truncated: Literal[False] = False
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunking_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    embedding_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = EMBEDDING_VERSION

    @model_validator(mode="after")
    def validate_vector(self) -> EmbeddedChunk:
        if len(self.embedding) != self.embedding_dimensions:
            raise ValueError("dimensão declarada diverge do vetor")
        if not all(math.isfinite(value) for value in self.embedding):
            raise ValueError("vetor contém valor não finito")
        return self


class EmbeddingCheckpoint(BaseModel):
    """Progresso local confirmado no embeddings.jsonl."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    status: Literal["in_progress", "completed"] = "in_progress"
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunking_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunks_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    total_chunks: Annotated[int, Field(gt=0)]
    next_chunk_index: Annotated[int, Field(ge=0)]
    embedded_chunks: Annotated[int, Field(ge=0)] = 0
    embedding_provider: Literal["vertex_ai"] = EMBEDDING_PROVIDER
    embedding_model: Annotated[str, Field(pattern=_MODEL_PATTERN, max_length=128)]
    embedding_dimensions: Annotated[int, Field(ge=1, le=3072)]
    embedding_task_type: Literal["RETRIEVAL_DOCUMENT"] = EMBEDDING_TASK_TYPE
    embedding_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = EMBEDDING_VERSION
    batch_size: Annotated[int, Field(ge=1, le=5)]
    request_count: Annotated[int, Field(ge=0)] = 0
    input_token_count: Annotated[int, Field(ge=0)] = 0
    input_character_count: Annotated[int, Field(ge=0)] = 0
    truncated_chunks: Literal[0] = 0
    started_at: AwareDatetime
    updated_at: AwareDatetime

    @model_validator(mode="after")
    def validate_progress(self) -> EmbeddingCheckpoint:
        if self.embedded_chunks != self.next_chunk_index:
            raise ValueError("embedded_chunks diverge do próximo índice")
        if self.next_chunk_index > self.total_chunks:
            raise ValueError("checkpoint ultrapassa o total de chunks")
        if self.status == "completed" and self.next_chunk_index != self.total_chunks:
            raise ValueError("checkpoint completo deve cobrir todos os chunks")
        return self


class EmbeddingManifest(BaseModel):
    """Manifesto final e versionado dos embeddings de um documento."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    source_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    title: Annotated[str, Field(min_length=1)]
    source_url: Annotated[str, Field(min_length=1)]
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunking_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunking_status: Literal["completed", "completed_with_skipped_pages"]
    chunks_storage_provider: Literal["s3", "gcs"]
    chunks_storage_uri: Annotated[str, Field(min_length=1)]
    chunks_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    chunks_content_length: Annotated[int, Field(gt=0)]
    chunk_count: Annotated[int, Field(gt=0)]
    embedding_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = EMBEDDING_VERSION
    embedding_provider: Literal["vertex_ai"] = EMBEDDING_PROVIDER
    embedding_model: Annotated[str, Field(pattern=_MODEL_PATTERN, max_length=128)]
    embedding_dimensions: Annotated[int, Field(ge=1, le=3072)]
    embedding_task_type: Literal["RETRIEVAL_DOCUMENT"] = EMBEDDING_TASK_TYPE
    auto_truncate: Literal[False] = False
    batch_size: Annotated[int, Field(ge=1, le=5)]
    status: Literal["completed"] = "completed"
    embedded_chunks: Annotated[int, Field(gt=0)]
    request_count: Annotated[int, Field(gt=0)]
    input_token_count: Annotated[int, Field(ge=0)]
    input_character_count: Annotated[int, Field(gt=0)]
    truncated_chunks: Literal[0] = 0
    embeddings_storage_provider: Literal["s3", "gcs"]
    embeddings_storage_uri: Annotated[str, Field(min_length=1)]
    embeddings_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    embeddings_content_length: Annotated[int, Field(gt=0)]
    started_at: AwareDatetime
    completed_at: AwareDatetime

    @model_validator(mode="after")
    def validate_manifest(self) -> EmbeddingManifest:
        if self.embedded_chunks != self.chunk_count:
            raise ValueError("manifesto não cobre todos os chunks")
        return self


def same_embedding_artifact(existing: EmbeddingManifest, requested: EmbeddingManifest) -> bool:
    """Compara identidade e conteúdo determinísticos, ignorando timestamps."""

    fields = (
        "schema_version",
        "source_id",
        "document_id",
        "document_sha256",
        "title",
        "source_url",
        "extraction_version",
        "chunking_version",
        "chunking_status",
        "chunks_storage_provider",
        "chunks_storage_uri",
        "chunks_sha256",
        "chunks_content_length",
        "chunk_count",
        "embedding_version",
        "embedding_provider",
        "embedding_model",
        "embedding_dimensions",
        "embedding_task_type",
        "auto_truncate",
        "batch_size",
        "status",
        "embedded_chunks",
        "request_count",
        "input_token_count",
        "input_character_count",
        "truncated_chunks",
        "embeddings_storage_provider",
        "embeddings_storage_uri",
        "embeddings_sha256",
        "embeddings_content_length",
    )
    return all(getattr(existing, field) == getattr(requested, field) for field in fields)


def manifest_matches_chunking(
    embedding: EmbeddingManifest,
    chunking: ChunkingManifest,
) -> bool:
    return (
        embedding.source_id == chunking.source_id
        and embedding.document_id == chunking.document_id
        and embedding.document_sha256 == chunking.document_sha256
        and embedding.title == chunking.title
        and embedding.source_url == chunking.source_url
        and embedding.extraction_version == chunking.extraction_version
        and embedding.chunking_version == chunking.chunking_version
        and embedding.chunking_status == chunking.status
        and embedding.chunks_storage_provider == chunking.chunks_storage_provider
        and embedding.chunks_storage_uri == chunking.chunks_storage_uri
        and embedding.chunks_sha256 == chunking.chunks_sha256
        and embedding.chunks_content_length == chunking.chunks_content_length
        and embedding.chunk_count == chunking.chunk_count
    )


@dataclass(frozen=True, slots=True)
class EmbeddingRun:
    manifests: tuple[EmbeddingManifest, ...]
    attempted_count: int
    embedded_count: int
    resumed_count: int
    unchanged_count: int
    failed_count: int
    embedded_chunks: int
    resumed_chunks: int
    request_count: int
    input_token_count: int
    input_character_count: int
