from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

import fauna_rag_scraper.storage.factory as factory
from fauna_rag_scraper.config import ScraperSettings


def _settings(**updates: Any) -> ScraperSettings:
    values: dict[str, Any] = {
        "app_env": "test",
        "log_level": "INFO",
        "concurrency": 1,
        "delay_seconds": 0,
        "timeout_seconds": 5,
        "max_attempts": 3,
        "artifact_storage_backend": "s3",
        "storage_bucket": "fauna-rag",
        "storage_raw_prefix": "raw",
        "storage_download_manifest_prefix": "manifests/downloads",
        "storage_timeout_seconds": 45,
        "s3_endpoint_url": "http://127.0.0.1:9000",
        "s3_region_name": "us-east-1",
        "s3_access_key_id": "local-user",
        "s3_secret_access_key": SecretStr("local-password"),
        "s3_addressing_style": "path",
        "s3_verify_tls": True,
        "google_cloud_project": None,
        "pdf_max_size_bytes": 1024,
        "pdf_download_chunk_size_bytes": 65536,
        "download_temp_directory": Path("unused"),
    }
    values.update(updates)
    return ScraperSettings.model_construct(**values)


def test_factory_builds_s3_adapter_and_unwraps_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    marker = object()

    def fake_s3(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return marker

    monkeypatch.setattr(factory, "S3ArtifactStorage", fake_s3)

    storage = factory.create_artifact_storage(_settings())

    assert storage is marker
    assert captured == {
        "bucket_name": "fauna-rag",
        "raw_prefix": "raw",
        "manifest_prefix": "manifests/downloads",
        "endpoint_url": "http://127.0.0.1:9000",
        "region_name": "us-east-1",
        "access_key_id": "local-user",
        "secret_access_key": "local-password",
        "timeout_seconds": 45,
        "addressing_style": "path",
        "verify_tls": True,
    }


def test_factory_switches_to_gcs_without_s3_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    marker = object()

    def fake_gcs(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return marker

    monkeypatch.setattr(factory, "GcsArtifactStorage", fake_gcs)

    storage = factory.create_artifact_storage(
        _settings(
            artifact_storage_backend="gcs",
            google_cloud_project="fauna-rag-project",
        )
    )

    assert storage is marker
    assert captured == {
        "bucket_name": "fauna-rag",
        "raw_prefix": "raw",
        "manifest_prefix": "manifests/downloads",
        "project": "fauna-rag-project",
        "timeout_seconds": 45,
    }
