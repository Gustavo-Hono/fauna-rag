"""Seleção centralizada do backend de artefatos."""

from __future__ import annotations

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage
from fauna_rag_scraper.storage.gcs import GcsArtifactStorage
from fauna_rag_scraper.storage.s3 import S3ArtifactStorage


def create_artifact_storage(settings: ScraperSettings) -> ExtractionArtifactStorage:
    """Constrói o adapter configurado sem vazar decisões para o pipeline."""

    bucket = settings.require_storage_bucket()
    if settings.artifact_storage_backend == "gcs":
        return GcsArtifactStorage(
            bucket_name=bucket,
            raw_prefix=settings.storage_raw_prefix,
            manifest_prefix=settings.storage_download_manifest_prefix,
            project=settings.google_cloud_project,
            timeout_seconds=settings.storage_timeout_seconds,
        )

    secret = (
        settings.s3_secret_access_key.get_secret_value()
        if settings.s3_secret_access_key is not None
        else None
    )
    return S3ArtifactStorage(
        bucket_name=bucket,
        raw_prefix=settings.storage_raw_prefix,
        manifest_prefix=settings.storage_download_manifest_prefix,
        endpoint_url=settings.s3_endpoint_url,
        region_name=settings.s3_region_name,
        access_key_id=settings.s3_access_key_id,
        secret_access_key=secret,
        timeout_seconds=settings.storage_timeout_seconds,
        addressing_style=settings.s3_addressing_style,
        verify_tls=settings.s3_verify_tls,
    )


build_artifact_storage = create_artifact_storage
