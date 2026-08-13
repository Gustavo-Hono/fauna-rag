"""Carregamento validado de configuração YAML e variáveis de ambiente."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from fauna_rag_scraper.models import SourceConfig, SourcesConfig


class ConfigurationError(ValueError):
    """Configuração ausente ou inválida."""


class ScraperSettings(BaseSettings):
    """Opções operacionais compartilhadas pela ingestão."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    app_env: str = Field(default="development", validation_alias="APP_ENV")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    concurrency: int = Field(default=2, ge=1, le=16, validation_alias="SCRAPER_CONCURRENCY")
    delay_seconds: float = Field(
        default=2.0,
        ge=0,
        le=60,
        validation_alias="SCRAPER_DELAY_SECONDS",
    )
    timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=300,
        validation_alias="SCRAPER_TIMEOUT_SECONDS",
    )
    max_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        validation_alias="SCRAPER_MAX_RETRIES",
    )

    artifact_storage_backend: Literal["s3", "gcs"] = Field(
        default="s3",
        validation_alias=AliasChoices("ARTIFACT_STORAGE_BACKEND", "STORAGE_BACKEND"),
    )
    storage_bucket: str | None = Field(
        default=None,
        validation_alias=AliasChoices("STORAGE_BUCKET", "S3_BUCKET", "GCS_BUCKET"),
    )
    storage_raw_prefix: str = Field(
        default="raw",
        validation_alias=AliasChoices("STORAGE_RAW_PREFIX", "GCS_RAW_PREFIX"),
    )
    storage_download_manifest_prefix: str = Field(
        default="manifests/downloads",
        validation_alias=AliasChoices(
            "STORAGE_DOWNLOAD_MANIFEST_PREFIX",
            "GCS_DOWNLOAD_MANIFEST_PREFIX",
        ),
    )
    storage_processed_prefix: str = Field(
        default="processed",
        validation_alias="STORAGE_PROCESSED_PREFIX",
    )
    storage_extraction_manifest_prefix: str = Field(
        default="manifests/extractions",
        validation_alias="STORAGE_EXTRACTION_MANIFEST_PREFIX",
    )
    storage_chunking_manifest_prefix: str = Field(
        default="manifests/chunking",
        validation_alias="STORAGE_CHUNKING_MANIFEST_PREFIX",
    )
    storage_embedding_manifest_prefix: str = Field(
        default="manifests/embeddings",
        validation_alias="STORAGE_EMBEDDING_MANIFEST_PREFIX",
    )
    storage_knowledge_index_prefix: str = Field(
        default="indexes/knowledge",
        validation_alias=AliasChoices(
            "STORAGE_KNOWLEDGE_INDEX_PREFIX",
            "GCS_KNOWLEDGE_INDEX_PREFIX",
        ),
    )
    storage_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        le=600,
        validation_alias=AliasChoices("STORAGE_TIMEOUT_SECONDS", "GCS_TIMEOUT_SECONDS"),
    )

    s3_endpoint_url: str | None = Field(
        default="http://127.0.0.1:9000",
        validation_alias="S3_ENDPOINT_URL",
    )
    s3_region_name: str = Field(default="us-east-1", validation_alias="S3_REGION")
    s3_access_key_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "S3_ACCESS_KEY_ID",
            "AWS_ACCESS_KEY_ID",
            "MINIO_ROOT_USER",
        ),
    )
    s3_secret_access_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "S3_SECRET_ACCESS_KEY",
            "AWS_SECRET_ACCESS_KEY",
            "MINIO_ROOT_PASSWORD",
        ),
    )
    s3_addressing_style: Literal["auto", "path", "virtual"] = Field(
        default="path",
        validation_alias="S3_ADDRESSING_STYLE",
    )
    s3_verify_tls: bool = Field(default=True, validation_alias="S3_VERIFY_TLS")

    google_cloud_project: str | None = Field(
        default=None,
        min_length=6,
        max_length=63,
        pattern=r"^[a-z][a-z0-9-]*[a-z0-9]$",
        validation_alias="GOOGLE_CLOUD_PROJECT",
    )

    pdf_max_size_bytes: int = Field(
        default=524_288_000,
        ge=5,
        validation_alias="PDF_MAX_SIZE_BYTES",
    )
    pdf_download_chunk_size_bytes: int = Field(
        default=1_048_576,
        ge=65_536,
        le=8_388_608,
        validation_alias="PDF_DOWNLOAD_CHUNK_SIZE_BYTES",
    )
    download_temp_directory: Path = Field(
        default=Path("data/local-cache/downloads"),
        validation_alias="DOWNLOAD_TEMP_DIRECTORY",
    )
    extraction_cache_directory: Path = Field(
        default=Path("data/local-cache/extraction"),
        validation_alias="EXTRACTION_CACHE_DIRECTORY",
    )
    chunking_cache_directory: Path = Field(
        default=Path("data/local-cache/chunking"),
        validation_alias="CHUNKING_CACHE_DIRECTORY",
    )
    chunk_target_tokens: int = Field(
        default=800,
        ge=32,
        le=4096,
        validation_alias="CHUNK_TARGET_TOKENS",
    )
    chunk_max_tokens: int = Field(
        default=900,
        ge=32,
        le=4096,
        validation_alias="CHUNK_MAX_TOKENS",
    )
    chunk_overlap_tokens: int = Field(
        default=120,
        ge=0,
        le=1024,
        validation_alias="CHUNK_OVERLAP_TOKENS",
    )
    embedding_cache_directory: Path = Field(
        default=Path("data/local-cache/embeddings"),
        validation_alias="EMBEDDING_CACHE_DIRECTORY",
    )
    vertex_ai_location: str = Field(
        default="us-central1",
        pattern=r"^[a-z][a-z0-9-]{0,62}$",
        validation_alias="VERTEX_AI_LOCATION",
    )
    embedding_model: str = Field(
        default="text-multilingual-embedding-002",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._@-]*$",
        validation_alias="EMBEDDING_MODEL",
    )
    embedding_dimensions: int = Field(
        default=768,
        ge=1,
        le=3072,
        validation_alias="EMBEDDING_DIMENSIONS",
    )
    embedding_batch_size: int = Field(
        default=5,
        ge=1,
        le=5,
        validation_alias="EMBEDDING_BATCH_SIZE",
    )
    embedding_request_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=300,
        validation_alias="EMBEDDING_REQUEST_TIMEOUT_SECONDS",
    )
    embedding_max_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        validation_alias="EMBEDDING_MAX_ATTEMPTS",
    )
    embedding_retry_base_seconds: float = Field(
        default=1.0,
        ge=0,
        le=60,
        validation_alias="EMBEDDING_RETRY_BASE_SECONDS",
    )
    indexing_cache_directory: Path = Field(
        default=Path("data/local-cache/indexing"),
        validation_alias="INDEXING_CACHE_DIRECTORY",
    )
    index_build_batch_size: int = Field(
        default=256,
        ge=1,
        le=8192,
        validation_alias="INDEX_BUILD_BATCH_SIZE",
    )

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL inválido")
        return normalized

    @field_validator("artifact_storage_backend", mode="before")
    @classmethod
    def normalize_storage_backend(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    @field_validator(
        "storage_raw_prefix",
        "storage_download_manifest_prefix",
        "storage_processed_prefix",
        "storage_extraction_manifest_prefix",
        "storage_chunking_manifest_prefix",
        "storage_embedding_manifest_prefix",
        "storage_knowledge_index_prefix",
    )
    @classmethod
    def normalize_storage_prefix(cls, value: str) -> str:
        normalized = value.strip().strip("/")
        if not normalized or any(part in {"", ".", ".."} for part in normalized.split("/")):
            raise ValueError("prefixo de armazenamento inválido")
        return normalized

    @field_validator("storage_bucket")
    @classmethod
    def validate_bucket_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized or normalized.startswith(("gs://", "s3://")) or "/" in normalized:
            raise ValueError("STORAGE_BUCKET deve conter somente o nome do bucket")
        return normalized

    @field_validator("s3_endpoint_url", mode="before")
    @classmethod
    def normalize_optional_endpoint(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip()
            return normalized or None
        return value

    @model_validator(mode="after")
    def validate_chunking_limits(self) -> ScraperSettings:
        if self.chunk_target_tokens > self.chunk_max_tokens:
            raise ValueError("CHUNK_TARGET_TOKENS não pode exceder CHUNK_MAX_TOKENS")
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS deve ser menor que CHUNK_TARGET_TOKENS")
        return self

    def require_storage_bucket(self) -> str:
        if self.storage_bucket is None:
            raise ConfigurationError(
                "STORAGE_BUCKET (antes GCS_BUCKET) é obrigatório para o comando download"
            )
        return self.storage_bucket

    def require_google_cloud_project(self) -> str:
        if self.google_cloud_project is None:
            raise ConfigurationError("GOOGLE_CLOUD_PROJECT é obrigatório para o comando embed")
        project = self.google_cloud_project.strip()
        if not project:
            raise ConfigurationError("GOOGLE_CLOUD_PROJECT é obrigatório para o comando embed")
        return project

    @property
    def gcs_bucket(self) -> str | None:
        """Alias temporário para configurações locais do schema anterior."""

        return self.storage_bucket

    @property
    def gcs_raw_prefix(self) -> str:
        return self.storage_raw_prefix

    @property
    def gcs_download_manifest_prefix(self) -> str:
        return self.storage_download_manifest_prefix

    @property
    def gcs_timeout_seconds(self) -> float:
        return self.storage_timeout_seconds

    def require_gcs_bucket(self) -> str:
        """Alias temporário; novos chamadores devem usar require_storage_bucket."""

        return self.require_storage_bucket()


def load_sources(path: Path, source_id: str | None = None) -> list[SourceConfig]:
    """Carrega as fontes e opcionalmente seleciona uma delas pelo id."""

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigurationError(f"não foi possível ler {path}") from error
    except yaml.YAMLError as error:
        raise ConfigurationError("sources.yaml contém YAML inválido") from error

    if not isinstance(raw, dict):
        raise ConfigurationError("sources.yaml deve conter um objeto na raiz")

    try:
        config = SourcesConfig.model_validate(_string_key_mapping(raw))
    except ValidationError as error:
        raise ConfigurationError(str(error)) from error

    if source_id is None:
        return list(config.sources)

    selected = [source for source in config.sources if source.id == source_id]
    if not selected:
        raise ConfigurationError(f"fonte não cadastrada: {source_id}")
    return selected


def _string_key_mapping(value: dict[Any, Any]) -> dict[str, Any]:
    if not all(isinstance(key, str) for key in value):
        raise ConfigurationError("as chaves de sources.yaml devem ser texto")
    return {str(key): item for key, item in value.items()}
