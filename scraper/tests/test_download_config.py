from __future__ import annotations

from pathlib import Path

import pytest

from fauna_rag_scraper.config import ConfigurationError, ScraperSettings


def _settings_without_dotenv() -> ScraperSettings:
    return ScraperSettings(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_reads_common_and_s3_settings_from_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary_directory = tmp_path / "downloads"
    extraction_directory = tmp_path / "extraction"
    chunking_directory = tmp_path / "chunking"
    monkeypatch.setenv("ARTIFACT_STORAGE_BACKEND", "S3")
    monkeypatch.setenv("STORAGE_BUCKET", "bucket-test")
    monkeypatch.setenv("STORAGE_RAW_PREFIX", "/custom/raw/")
    monkeypatch.setenv(
        "STORAGE_DOWNLOAD_MANIFEST_PREFIX",
        "/custom/manifests/",
    )
    monkeypatch.setenv("STORAGE_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("STORAGE_PROCESSED_PREFIX", "/custom/processed/")
    monkeypatch.setenv(
        "STORAGE_EXTRACTION_MANIFEST_PREFIX",
        "/custom/extractions/",
    )
    monkeypatch.setenv("STORAGE_CHUNKING_MANIFEST_PREFIX", "/custom/chunking/")
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://minio:9000")
    monkeypatch.setenv("S3_REGION", "sa-east-1")
    monkeypatch.setenv("S3_ACCESS_KEY_ID", "minio-user")
    monkeypatch.setenv("S3_SECRET_ACCESS_KEY", "minio-password")
    monkeypatch.setenv("S3_ADDRESSING_STYLE", "path")
    monkeypatch.setenv("S3_VERIFY_TLS", "false")
    monkeypatch.setenv("PDF_MAX_SIZE_BYTES", "123456")
    monkeypatch.setenv("PDF_DOWNLOAD_CHUNK_SIZE_BYTES", "65536")
    monkeypatch.setenv("DOWNLOAD_TEMP_DIRECTORY", str(temporary_directory))
    monkeypatch.setenv("EXTRACTION_CACHE_DIRECTORY", str(extraction_directory))
    monkeypatch.setenv("CHUNKING_CACHE_DIRECTORY", str(chunking_directory))
    monkeypatch.setenv("CHUNK_TARGET_TOKENS", "700")
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "850")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "100")

    settings = _settings_without_dotenv()

    assert settings.artifact_storage_backend == "s3"
    assert settings.require_storage_bucket() == "bucket-test"
    assert settings.storage_raw_prefix == "custom/raw"
    assert settings.storage_download_manifest_prefix == "custom/manifests"
    assert settings.storage_processed_prefix == "custom/processed"
    assert settings.storage_extraction_manifest_prefix == "custom/extractions"
    assert settings.storage_chunking_manifest_prefix == "custom/chunking"
    assert settings.storage_timeout_seconds == 45
    assert settings.s3_endpoint_url == "http://minio:9000"
    assert settings.s3_region_name == "sa-east-1"
    assert settings.s3_access_key_id == "minio-user"
    assert settings.s3_secret_access_key is not None
    assert settings.s3_secret_access_key.get_secret_value() == "minio-password"
    assert settings.s3_addressing_style == "path"
    assert settings.s3_verify_tls is False
    assert settings.pdf_max_size_bytes == 123456
    assert settings.pdf_download_chunk_size_bytes == 65536
    assert settings.download_temp_directory == temporary_directory
    assert settings.extraction_cache_directory == extraction_directory
    assert settings.chunking_cache_directory == chunking_directory
    assert settings.chunk_target_tokens == 700
    assert settings.chunk_max_tokens == 850
    assert settings.chunk_overlap_tokens == 100


def test_reads_legacy_gcs_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORAGE_BACKEND", "GCS")
    monkeypatch.setenv("GCS_BUCKET", "legacy-bucket")
    monkeypatch.setenv("GCS_RAW_PREFIX", "/legacy/raw/")
    monkeypatch.setenv(
        "GCS_DOWNLOAD_MANIFEST_PREFIX",
        "/legacy/manifests/",
    )
    monkeypatch.setenv("GCS_TIMEOUT_SECONDS", "60")

    settings = _settings_without_dotenv()

    assert settings.artifact_storage_backend == "gcs"
    assert settings.require_gcs_bucket() == "legacy-bucket"
    assert settings.gcs_raw_prefix == "legacy/raw"
    assert settings.gcs_download_manifest_prefix == "legacy/manifests"
    assert settings.gcs_timeout_seconds == 60


def test_reads_minio_credentials_as_s3_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINIO_ROOT_USER", "local-user")
    monkeypatch.setenv("MINIO_ROOT_PASSWORD", "local-password")

    settings = _settings_without_dotenv()

    assert settings.s3_access_key_id == "local-user"
    assert settings.s3_secret_access_key is not None
    assert settings.s3_secret_access_key.get_secret_value() == "local-password"


def test_download_requires_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("STORAGE_BUCKET", "S3_BUCKET", "GCS_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    settings = _settings_without_dotenv()

    with pytest.raises(
        ConfigurationError,
        match="STORAGE_BUCKET",
    ):
        settings.require_storage_bucket()


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        (
            {"CHUNK_TARGET_TOKENS": "901", "CHUNK_MAX_TOKENS": "900"},
            "CHUNK_TARGET_TOKENS",
        ),
        (
            {"CHUNK_TARGET_TOKENS": "120", "CHUNK_OVERLAP_TOKENS": "120"},
            "CHUNK_OVERLAP_TOKENS",
        ),
    ],
)
def test_rejects_inconsistent_chunking_limits(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    message: str,
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=message):
        _settings_without_dotenv()
