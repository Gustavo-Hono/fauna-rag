"""Modelos persistidos pelo estágio de chunking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from fauna_rag_scraper.extraction.models import ExtractionManifest

CHUNKING_VERSION = "v1"
_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,218}[a-z0-9])?$"
_DOCUMENT_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$"
_SHA256_PATTERN = r"^[a-f0-9]{64}$"
_VERSION_PATTERN = r"^v[1-9][0-9]*$"


class TextChunk(BaseModel):
    """Trecho citável derivado de uma única página física."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    chunk_id: Annotated[str, Field(pattern=_ID_PATTERN, max_length=220)]
    chunk_index: Annotated[int, Field(ge=0)]
    page_chunk_index: Annotated[int, Field(ge=0)]
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    title: Annotated[str, Field(min_length=1)]
    pdf_page_index_start: Annotated[int, Field(ge=0)]
    pdf_page_index_end: Annotated[int, Field(ge=0)]
    page_start: Annotated[int, Field(ge=1)]
    page_end: Annotated[int, Field(ge=1)]
    printed_page_label: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    text: Annotated[str, Field(min_length=1)]
    text_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    character_count: Annotated[int, Field(gt=0)]
    estimated_token_count: Annotated[int, Field(gt=0)]
    source_url: Annotated[str, Field(min_length=1)]
    common_names: tuple[str, ...] = ()
    scientific_names: tuple[str, ...] = ()
    section: Annotated[str, Field(min_length=1, max_length=160)] | None = None
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunking_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = CHUNKING_VERSION

    @model_validator(mode="after")
    def validate_chunk(self) -> TextChunk:
        if self.pdf_page_index_start != self.pdf_page_index_end:
            raise ValueError("chunks do Marco 4 não atravessam páginas físicas")
        if self.page_start != self.page_end:
            raise ValueError("chunks do Marco 4 não atravessam páginas")
        if self.page_start != self.pdf_page_index_start + 1:
            raise ValueError("page_start diverge do índice físico")
        if self.character_count != len(self.text):
            raise ValueError("character_count diverge do texto do chunk")
        if len(set(self.common_names)) != len(self.common_names):
            raise ValueError("common_names contém duplicatas")
        if len(set(self.scientific_names)) != len(self.scientific_names):
            raise ValueError("scientific_names contém duplicatas")
        return self


class ChunkingCheckpoint(BaseModel):
    """Progresso local confirmado no chunks.jsonl."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    status: Literal["in_progress", "completed"] = "in_progress"
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    chunking_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = CHUNKING_VERSION
    pages_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    total_pages: Annotated[int, Field(gt=0)]
    next_page_index: Annotated[int, Field(ge=0)]
    chunked_pages: Annotated[int, Field(ge=0)] = 0
    skipped_pages: Annotated[int, Field(ge=0)] = 0
    chunk_count: Annotated[int, Field(ge=0)] = 0
    started_at: AwareDatetime
    updated_at: AwareDatetime

    @model_validator(mode="after")
    def validate_progress(self) -> ChunkingCheckpoint:
        if self.chunked_pages + self.skipped_pages != self.next_page_index:
            raise ValueError("contadores de páginas divergem do próximo índice")
        if self.next_page_index > self.total_pages:
            raise ValueError("checkpoint ultrapassa o total de páginas")
        if self.status == "completed" and self.next_page_index != self.total_pages:
            raise ValueError("checkpoint completo deve cobrir todas as páginas")
        return self


class ChunkingManifest(BaseModel):
    """Manifesto final e versionado de chunks de um documento."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    source_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    title: Annotated[str, Field(min_length=1)]
    source_url: Annotated[str, Field(min_length=1)]
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)]
    extraction_status: Literal["completed", "completed_with_errors"]
    pages_storage_provider: Literal["s3", "gcs"]
    pages_storage_uri: Annotated[str, Field(min_length=1)]
    pages_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    pages_content_length: Annotated[int, Field(gt=0)]
    chunking_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = CHUNKING_VERSION
    target_tokens: Annotated[int, Field(gt=0)]
    max_tokens: Annotated[int, Field(gt=0)]
    overlap_tokens: Annotated[int, Field(ge=0)]
    status: Literal["completed", "completed_with_skipped_pages"]
    total_pages: Annotated[int, Field(gt=0)]
    chunked_pages: Annotated[int, Field(ge=0)]
    skipped_pages: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(gt=0)]
    chunks_storage_provider: Literal["s3", "gcs"]
    chunks_storage_uri: Annotated[str, Field(min_length=1)]
    chunks_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    chunks_content_length: Annotated[int, Field(gt=0)]
    started_at: AwareDatetime
    completed_at: AwareDatetime

    @model_validator(mode="after")
    def validate_manifest(self) -> ChunkingManifest:
        if self.chunked_pages + self.skipped_pages != self.total_pages:
            raise ValueError("contadores do manifesto não cobrem as páginas")
        expected = "completed_with_skipped_pages" if self.skipped_pages else "completed"
        if self.status != expected:
            raise ValueError("status diverge das páginas ignoradas")
        if self.target_tokens > self.max_tokens:
            raise ValueError("target_tokens excede max_tokens")
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens deve ser menor que target_tokens")
        return self


def same_chunking_artifact(existing: ChunkingManifest, requested: ChunkingManifest) -> bool:
    """Compara a identidade determinística e ignora timestamps de execução."""

    fields = (
        "schema_version",
        "source_id",
        "document_id",
        "document_sha256",
        "title",
        "source_url",
        "extraction_version",
        "extraction_status",
        "pages_storage_provider",
        "pages_storage_uri",
        "pages_sha256",
        "pages_content_length",
        "chunking_version",
        "target_tokens",
        "max_tokens",
        "overlap_tokens",
        "status",
        "total_pages",
        "chunked_pages",
        "skipped_pages",
        "chunk_count",
        "chunks_storage_provider",
        "chunks_storage_uri",
        "chunks_sha256",
        "chunks_content_length",
    )
    return all(getattr(existing, field) == getattr(requested, field) for field in fields)


def manifest_matches_extraction(
    chunking: ChunkingManifest,
    extraction: ExtractionManifest,
) -> bool:
    return (
        chunking.source_id == extraction.source_id
        and chunking.document_id == extraction.document_id
        and chunking.document_sha256 == extraction.document_sha256
        and chunking.title == extraction.title
        and chunking.source_url == extraction.pdf_url
        and chunking.extraction_version == extraction.extraction_version
        and chunking.extraction_status == extraction.status
        and chunking.pages_storage_provider == extraction.pages_storage_provider
        and chunking.pages_storage_uri == extraction.pages_storage_uri
        and chunking.pages_sha256 == extraction.pages_sha256
        and chunking.pages_content_length == extraction.pages_content_length
        and chunking.total_pages == extraction.total_pages
    )


@dataclass(frozen=True, slots=True)
class ChunkingRun:
    manifests: tuple[ChunkingManifest, ...]
    attempted_count: int
    chunked_count: int
    resumed_count: int
    unchanged_count: int
    failed_count: int
    chunk_count: int
    chunked_pages: int
    skipped_pages: int
    resumed_pages: int
