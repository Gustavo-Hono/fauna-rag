"""Modelos persistidos e resultados do estágio de extração."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from fauna_rag_scraper.downloading.models import DownloadManifest

EXTRACTION_VERSION = "v1"
_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$"
_SHA256_PATTERN = r"^[a-f0-9]{64}$"
_VERSION_PATTERN = r"^v[1-9][0-9]*$"


class ExtractedPage(BaseModel):
    """Uma página física do PDF e o texto que pôde ser extraído dela."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    document_id: Annotated[str, Field(pattern=_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    pdf_page_index: Annotated[int, Field(ge=0)]
    page_number: Annotated[int, Field(ge=1)]
    printed_page_label: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    text: str
    character_count: Annotated[int, Field(ge=0)]
    extraction_status: Literal["ok", "possible_scanned_page", "failed"]
    error_code: Annotated[str, Field(min_length=1, max_length=128)] | None = None
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = EXTRACTION_VERSION

    @model_validator(mode="after")
    def validate_page(self) -> ExtractedPage:
        if self.page_number != self.pdf_page_index + 1:
            raise ValueError("page_number deve ser pdf_page_index + 1")
        if self.character_count != len(self.text):
            raise ValueError("character_count diverge do texto")
        if self.extraction_status == "ok" and not self.text:
            raise ValueError("página ok deve conter texto")
        if self.extraction_status != "ok" and self.text:
            raise ValueError("página vazia ou falha não deve conter texto")
        if self.extraction_status == "failed" and self.error_code is None:
            raise ValueError("página com falha deve registrar error_code")
        if self.extraction_status != "failed" and self.error_code is not None:
            raise ValueError("error_code só é permitido em página com falha")
        return self


class ExtractionCheckpoint(BaseModel):
    """Progresso local confirmado no pages.jsonl."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    status: Literal["in_progress", "completed"] = "in_progress"
    document_id: Annotated[str, Field(pattern=_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = EXTRACTION_VERSION
    total_pages: Annotated[int, Field(gt=0)]
    next_page_index: Annotated[int, Field(ge=0)]
    successful_pages: Annotated[int, Field(ge=0)] = 0
    empty_pages: Annotated[int, Field(ge=0)] = 0
    failed_pages: Annotated[int, Field(ge=0)] = 0
    started_at: AwareDatetime
    updated_at: AwareDatetime

    @model_validator(mode="after")
    def validate_progress(self) -> ExtractionCheckpoint:
        counted = self.successful_pages + self.empty_pages + self.failed_pages
        if counted != self.next_page_index:
            raise ValueError("contadores não correspondem ao próximo índice")
        if self.next_page_index > self.total_pages:
            raise ValueError("checkpoint ultrapassa o total de páginas")
        if self.status == "completed" and self.next_page_index != self.total_pages:
            raise ValueError("checkpoint completo deve cobrir todas as páginas")
        return self


class ExtractionManifest(BaseModel):
    """Manifesto final de uma versão de extração."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    source_id: Annotated[str, Field(pattern=_ID_PATTERN, max_length=111)]
    document_id: Annotated[str, Field(pattern=_ID_PATTERN, max_length=128)]
    document_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    title: Annotated[str, Field(min_length=1)]
    publisher: Annotated[str, Field(min_length=1)]
    source_page_url: Annotated[str, Field(min_length=1)]
    pdf_url: Annotated[str, Field(min_length=1)]
    pdf_storage_provider: Literal["s3", "gcs"]
    pdf_storage_uri: Annotated[str, Field(min_length=1)]
    pdf_storage_version_token: Annotated[str, Field(min_length=1)]
    pdf_storage_etag: str | None
    pdf_storage_crc32c: Annotated[str, Field(min_length=1)]
    pdf_content_length: Annotated[int, Field(gt=0)]
    extraction_version: Annotated[str, Field(pattern=_VERSION_PATTERN)] = EXTRACTION_VERSION
    status: Literal["completed", "completed_with_errors"]
    total_pages: Annotated[int, Field(gt=0)]
    successful_pages: Annotated[int, Field(ge=0)]
    empty_pages: Annotated[int, Field(ge=0)]
    failed_pages: Annotated[int, Field(ge=0)]
    pages_storage_provider: Literal["s3", "gcs"]
    pages_storage_uri: Annotated[str, Field(min_length=1)]
    pages_sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    pages_content_length: Annotated[int, Field(gt=0)]
    started_at: AwareDatetime
    completed_at: AwareDatetime

    @model_validator(mode="after")
    def validate_counts(self) -> ExtractionManifest:
        counted = self.successful_pages + self.empty_pages + self.failed_pages
        if counted != self.total_pages:
            raise ValueError("contadores do manifesto não cobrem todas as páginas")
        expected = "completed_with_errors" if self.failed_pages else "completed"
        if self.status != expected:
            raise ValueError("status do manifesto diverge das páginas com falha")
        return self


def same_extraction_artifact(
    existing: ExtractionManifest,
    requested: ExtractionManifest,
) -> bool:
    """Compara somente a identidade determinística, ignorando timestamps da execução."""

    fields = (
        "schema_version",
        "source_id",
        "document_id",
        "document_sha256",
        "pdf_storage_provider",
        "pdf_storage_uri",
        "pdf_storage_version_token",
        "pdf_storage_etag",
        "pdf_storage_crc32c",
        "pdf_content_length",
        "extraction_version",
        "status",
        "total_pages",
        "successful_pages",
        "empty_pages",
        "failed_pages",
        "pages_storage_provider",
        "pages_storage_uri",
        "pages_sha256",
        "pages_content_length",
    )
    return all(getattr(existing, field) == getattr(requested, field) for field in fields)


def manifest_matches_download(
    extraction: ExtractionManifest,
    download: DownloadManifest,
) -> bool:
    return (
        extraction.source_id == download.source_id
        and extraction.document_id == download.document_id
        and extraction.document_sha256 == download.sha256
        and extraction.pdf_storage_provider == download.storage_provider
        and extraction.pdf_storage_uri == download.storage_uri
        and extraction.pdf_storage_version_token == download.storage_version_token
        and extraction.pdf_storage_etag == download.storage_etag
        and extraction.pdf_storage_crc32c == download.storage_crc32c
        and extraction.pdf_content_length == download.content_length
    )


@dataclass(frozen=True, slots=True)
class ExtractionRun:
    manifests: tuple[ExtractionManifest, ...]
    attempted_count: int
    extracted_count: int
    resumed_count: int
    unchanged_count: int
    failed_count: int
    successful_pages: int
    empty_pages: int
    failed_pages: int
    resumed_pages: int
