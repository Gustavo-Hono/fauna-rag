"""Modelos do estágio de download."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

_CRC32C_PATTERN = r"^[A-Za-z0-9+/]{6}==$"

_DOCUMENT_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$"
_SHA256_PATTERN = r"^[a-f0-9]{64}$"


class DownloadManifest(BaseModel):
    """Manifesto persistido para um PDF validado."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2]
    source_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=111)]
    document_id: Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)]
    title: Annotated[str, Field(min_length=1)]
    publisher: Annotated[str, Field(min_length=1)]
    source_page_url: Annotated[str, Field(min_length=1)]
    pdf_url: Annotated[str, Field(min_length=1)]
    resolved_pdf_url: Annotated[str, Field(min_length=1)]
    category: Annotated[str, Field(min_length=1)]
    volume: str | None
    content_type: Literal["application/pdf"] = "application/pdf"
    storage_provider: Literal["s3", "gcs"]
    storage_uri: Annotated[str, Field(pattern=r"^(?:s3|gs)://[^/]+/.+$")]
    storage_version_token: Annotated[str, Field(min_length=1)]
    storage_etag: str | None
    storage_crc32c: Annotated[str, Field(pattern=_CRC32C_PATTERN)]
    sha256: Annotated[str, Field(pattern=_SHA256_PATTERN)]
    content_length: Annotated[int, Field(gt=0)]
    etag: str | None
    last_modified: str | None
    downloaded_at: AwareDatetime
    discovered_at: AwareDatetime
    status: Literal["downloaded"] = "downloaded"

    @model_validator(mode="after")
    def validate_storage_uri_scheme(self) -> DownloadManifest:
        expected_scheme = "s3://" if self.storage_provider == "s3" else "gs://"
        if not self.storage_uri.startswith(expected_scheme):
            raise ValueError("storage_uri não corresponde ao storage_provider")
        return self


def parse_download_manifest(
    value: str | bytes | bytearray | dict[str, Any],
) -> DownloadManifest:
    """Lê manifestos v2 e migra em memória o antigo schema GCS v1."""

    if isinstance(value, dict):
        payload = dict(value)
    else:
        payload = json.loads(value)
        if not isinstance(payload, dict):
            raise ValueError("manifesto deve ser um objeto JSON")

    if payload.get("schema_version") == 1:
        payload = _migrate_gcs_manifest_v1(payload)
    return DownloadManifest.model_validate(payload)


def _migrate_gcs_manifest_v1(payload: dict[str, Any]) -> dict[str, Any]:
    required = {"gcs_uri", "gcs_generation", "gcs_etag", "gcs_crc32c"}
    if not required.issubset(payload):
        return payload

    migrated = dict(payload)
    migrated["schema_version"] = 2
    migrated["storage_provider"] = "gcs"
    migrated["storage_uri"] = migrated.pop("gcs_uri")
    migrated["storage_version_token"] = str(migrated.pop("gcs_generation"))
    migrated["storage_etag"] = migrated.pop("gcs_etag")
    migrated["storage_crc32c"] = migrated.pop("gcs_crc32c")
    return migrated


@dataclass(frozen=True, slots=True)
class DownloadResponse:
    """Resultado do cliente HTTP antes da persistência no storage."""

    status: Literal["downloaded", "not_modified"]
    status_code: int
    final_url: str
    temporary_path: Path | None = None
    sha256: str | None = None
    crc32c: str | None = None
    content_length: int | None = None
    etag: str | None = None
    last_modified: str | None = None


@dataclass(frozen=True, slots=True)
class DownloadRun:
    """Resumo de uma execução do estágio de download."""

    manifests: tuple[DownloadManifest, ...]
    attempted_count: int
    downloaded_count: int
    unchanged_count: int
    failed_count: int
