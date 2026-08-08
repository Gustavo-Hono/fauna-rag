from __future__ import annotations

import base64
import hashlib
import logging
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import google_crc32c
import httpx
import pymupdf
import pytest
from botocore.client import Config
from botocore.exceptions import ClientError
from pydantic import SecretStr

from fauna_rag_scraper.chunking.models import ChunkingManifest
from fauna_rag_scraper.chunking.service import ChunkingService
from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.downloading.client import PdfDownloader
from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.downloading.service import DownloadService
from fauna_rag_scraper.extraction.models import ExtractionManifest
from fauna_rag_scraper.extraction.service import ExtractionService
from fauna_rag_scraper.identity import document_id_for
from fauna_rag_scraper.models import DiscoveredDocument, SourceConfig
from fauna_rag_scraper.storage.factory import create_artifact_storage
from fauna_rag_scraper.storage.s3 import S3ArtifactStorage, S3IntegrityError

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MINIO_INTEGRATION") != "1",
    reason="defina RUN_MINIO_INTEGRATION=1 para testar o MinIO real",
)


def test_minio_storage_contract_and_conditional_put_regression(
    tmp_path: Path,
) -> None:
    settings = ScraperSettings()
    bucket = settings.storage_bucket or "fauna-rag"
    endpoint = settings.s3_endpoint_url or "http://127.0.0.1:9000"
    access_key = settings.s3_access_key_id or "fauna_rag"
    secret_key = (
        settings.s3_secret_access_key.get_secret_value()
        if settings.s3_secret_access_key is not None
        else "fauna_rag_dev_password"
    )
    run_id = uuid.uuid4().hex
    root_prefix = f"integration-tests/{run_id}"

    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=settings.s3_region_name,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        verify=settings.s3_verify_tls,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
        ),
    )
    integration_settings = settings.model_copy(
        update={
            "artifact_storage_backend": "s3",
            "storage_bucket": bucket,
            "storage_raw_prefix": f"{root_prefix}/raw",
            "storage_download_manifest_prefix": f"{root_prefix}/manifests",
            "s3_endpoint_url": endpoint,
            "s3_access_key_id": access_key,
            "s3_secret_access_key": SecretStr(secret_key),
            "s3_addressing_style": "path",
        }
    )
    storage = create_artifact_storage(integration_settings)
    assert isinstance(storage, S3ArtifactStorage)

    document_id = f"integration-{run_id}"
    payload = b"%PDF-1.4\n% FaunaRAG integration test\n%%EOF\n"
    sha256 = hashlib.sha256(payload).hexdigest()
    checksum = google_crc32c.Checksum()
    checksum.update(payload)
    crc32c = base64.b64encode(checksum.digest()).decode("ascii")
    pdf_path = tmp_path / "integration.pdf"
    pdf_path.write_bytes(payload)

    try:
        versioning = client.get_bucket_versioning(Bucket=bucket)
        assert versioning["Status"] == "Enabled"

        stored = _run(
            storage.upload_pdf(
                document_id=document_id,
                sha256=sha256,
                crc32c=crc32c,
                content_length=len(payload),
                path=pdf_path,
                metadata={"source_id": "integration"},
            )
        )
        assert stored.uri == storage.pdf_uri(document_id, sha256)
        assert stored.size == len(payload)
        assert stored.crc32c == crc32c
        assert stored.version_token
        assert stored.etag is not None
        assert stored.version_token != stored.etag

        pdf_key = f"{root_prefix}/raw/pdfs/{document_id}/{sha256}.pdf"
        remote = client.get_object(Bucket=bucket, Key=pdf_key)
        try:
            remote_payload = remote["Body"].read()
        finally:
            remote["Body"].close()
        assert remote_payload == payload
        assert hashlib.sha256(remote_payload).hexdigest() == sha256
        assert remote["Metadata"]["crc32c"] == crc32c
        assert remote["VersionId"] == stored.version_token

        reused = _run(
            storage.upload_pdf(
                document_id=document_id,
                sha256=sha256,
                crc32c=crc32c,
                content_length=len(payload),
                path=pdf_path,
                metadata={"source_id": "integration"},
            )
        )
        assert reused.version_token == stored.version_token

        instant = datetime.now(UTC)
        manifest = DownloadManifest(
            schema_version=2,
            source_id="integration",
            document_id=document_id,
            title="Contrato MinIO",
            publisher="FaunaRAG",
            source_page_url="https://example.invalid/source",
            pdf_url="https://example.invalid/document.pdf",
            resolved_pdf_url="https://example.invalid/document.pdf",
            category="integration",
            volume=None,
            storage_provider="s3",
            storage_uri=stored.uri,
            storage_version_token=stored.version_token,
            storage_etag=stored.etag,
            storage_crc32c=stored.crc32c,
            sha256=sha256,
            content_length=len(payload),
            etag=None,
            last_modified=None,
            downloaded_at=instant,
            discovered_at=instant,
        )
        _run(storage.upload_download_manifest(manifest))
        state = _run(storage.get_download_manifest(document_id))
        assert state is not None
        assert state.manifest == manifest

        winner = manifest.model_copy(
            update={"etag": '"winner"', "downloaded_at": datetime.now(UTC)}
        )
        _run(
            storage.upload_download_manifest(
                winner,
                expected_latest_version_token=state.version_token,
            )
        )
        with pytest.raises(S3IntegrityError, match="concorrentemente"):
            _run(
                storage.upload_download_manifest(
                    manifest.model_copy(update={"etag": '"stale"'}),
                    expected_latest_version_token=state.version_token,
                )
            )

        missing_key = f"{root_prefix}/missing-if-match"
        with pytest.raises(ClientError) as captured:
            client.put_object(
                Bucket=bucket,
                Key=missing_key,
                Body=b"must-not-exist",
                IfMatch='"nonexistent-etag"',
            )
        status = captured.value.response["ResponseMetadata"]["HTTPStatusCode"]
        assert status == 404
        with pytest.raises(ClientError) as missing:
            client.head_object(Bucket=bucket, Key=missing_key)
        assert missing.value.response["ResponseMetadata"]["HTTPStatusCode"] == 404
    finally:
        _delete_all_versions(client, bucket=bucket, prefix=root_prefix)


def test_download_pipeline_is_idempotent_with_real_minio(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = ScraperSettings()
    bucket = settings.storage_bucket or "fauna-rag"
    endpoint = settings.s3_endpoint_url or "http://127.0.0.1:9000"
    access_key = settings.s3_access_key_id or "fauna_rag"
    secret_key = (
        settings.s3_secret_access_key.get_secret_value()
        if settings.s3_secret_access_key is not None
        else "fauna_rag_dev_password"
    )
    run_id = uuid.uuid4().hex
    root_prefix = f"integration-tests/{run_id}"
    integration_settings = settings.model_copy(
        update={
            "concurrency": 1,
            "delay_seconds": 0,
            "timeout_seconds": 5,
            "max_attempts": 1,
            "artifact_storage_backend": "s3",
            "storage_bucket": bucket,
            "storage_raw_prefix": f"{root_prefix}/raw",
            "storage_download_manifest_prefix": f"{root_prefix}/manifests",
            "s3_endpoint_url": endpoint,
            "s3_access_key_id": access_key,
            "s3_secret_access_key": SecretStr(secret_key),
            "s3_addressing_style": "path",
        }
    )
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=settings.s3_region_name,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        verify=settings.s3_verify_tls,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
        ),
    )
    storage = create_artifact_storage(integration_settings)

    source_id = "integration"
    pdf_url = f"https://www.gov.br/icmbio/{run_id}.pdf"
    document = DiscoveredDocument(
        schema_version=1,
        source_id=source_id,
        document_id=document_id_for(source_id, pdf_url),
        title="PDF de integração",
        publisher="ICMBio",
        source_page_url="https://www.gov.br/icmbio/integration",
        pdf_url=pdf_url,
        anchor_text="PDF de integração",
        category="integration",
        volume=None,
        discovered_at=datetime.now(UTC),
    )
    source = SourceConfig(
        id=source_id,
        name="Fonte de integração",
        publisher="ICMBio",
        category="integration",
        allowed_domains=["www.gov.br"],
        start_urls=["https://www.gov.br/icmbio/integration"],
    )
    payload = b"%PDF-1.4\n% FaunaRAG full pipeline\n%%EOF\n"
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.headers.get("if-none-match") == '"source-v1"':
            return httpx.Response(
                304,
                headers={"etag": '"source-v1"'},
                request=request,
            )
        return httpx.Response(
            200,
            headers={
                "content-type": "application/pdf",
                "content-length": str(len(payload)),
                "etag": '"source-v1"',
            },
            stream=httpx.ByteStream(payload),
            request=request,
        )

    downloader = PdfDownloader(
        temporary_directory=tmp_path / "downloads",
        max_size_bytes=1024,
        chunk_size_bytes=65536,
        timeout_seconds=5,
        max_attempts=1,
        transport=httpx.MockTransport(handler),
    )
    service = DownloadService(
        settings=integration_settings,
        downloader=downloader,
        storage=storage,
        sources=[source],
        logger=logging.getLogger("minio-pipeline-integration"),
    )

    async def exercise_pipeline() -> tuple[Any, Any]:
        first_run = await service.run([document])
        second_run = await service.run([document])
        return first_run, second_run

    try:
        first, second = _run(exercise_pipeline())

        assert first.failed_count == 0, [getattr(record, "fields", {}) for record in caplog.records]
        assert first.downloaded_count == 1
        assert first.unchanged_count == 0
        assert len(first.manifests) == 1
        assert first.manifests[0].storage_provider == "s3"
        assert first.manifests[0].storage_uri.startswith(f"s3://{bucket}/")

        assert second.failed_count == 0
        assert second.downloaded_count == 0
        assert second.unchanged_count == 1
        assert second.manifests[0].sha256 == first.manifests[0].sha256
        assert len(requests) == 2
        assert requests[1].headers["if-none-match"] == '"source-v1"'
        assert not list((tmp_path / "downloads").glob("*.part"))
    finally:
        _delete_all_versions(client, bucket=bucket, prefix=root_prefix)


def test_extraction_and_chunking_pipeline_is_idempotent_with_real_minio(
    tmp_path: Path,
) -> None:
    settings = ScraperSettings()
    bucket = settings.storage_bucket or "fauna-rag"
    endpoint = settings.s3_endpoint_url or "http://127.0.0.1:9000"
    access_key = settings.s3_access_key_id or "fauna_rag"
    secret_key = (
        settings.s3_secret_access_key.get_secret_value()
        if settings.s3_secret_access_key is not None
        else "fauna_rag_dev_password"
    )
    run_id = uuid.uuid4().hex
    root_prefix = f"integration-tests/{run_id}"
    integration_settings = settings.model_copy(
        update={
            "artifact_storage_backend": "s3",
            "storage_bucket": bucket,
            "storage_raw_prefix": f"{root_prefix}/raw",
            "storage_download_manifest_prefix": f"{root_prefix}/downloads",
            "storage_processed_prefix": f"{root_prefix}/processed",
            "storage_extraction_manifest_prefix": f"{root_prefix}/extractions",
            "storage_chunking_manifest_prefix": f"{root_prefix}/chunking",
            "extraction_cache_directory": tmp_path / "extraction-cache",
            "chunking_cache_directory": tmp_path / "chunking-cache",
            "s3_endpoint_url": endpoint,
            "s3_access_key_id": access_key,
            "s3_secret_access_key": SecretStr(secret_key),
            "s3_addressing_style": "path",
        }
    )
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=settings.s3_region_name,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        verify=settings.s3_verify_tls,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    storage = create_artifact_storage(integration_settings)
    document_id = f"integration-{run_id}"
    pdf_path = tmp_path / "extraction.pdf"
    pdf = pymupdf.open()
    try:
        pdf.new_page().insert_text((72, 72), "Primeira página")
        pdf.new_page()
        pdf.save(pdf_path, no_new_id=True)
    finally:
        pdf.close()
    payload = pdf_path.read_bytes()
    sha256 = hashlib.sha256(payload).hexdigest()
    checksum = google_crc32c.Checksum(payload)
    crc32c = base64.b64encode(checksum.digest()).decode("ascii")

    try:
        stored_pdf = _run(
            storage.upload_pdf(
                document_id=document_id,
                sha256=sha256,
                crc32c=crc32c,
                content_length=len(payload),
                path=pdf_path,
                metadata={"source_id": "integration"},
            )
        )
        instant = datetime.now(UTC)
        download = DownloadManifest(
            schema_version=2,
            source_id="integration",
            document_id=document_id,
            title="Extração MinIO",
            publisher="FaunaRAG",
            source_page_url="https://example.invalid/source",
            pdf_url="https://example.invalid/document.pdf",
            resolved_pdf_url="https://example.invalid/document.pdf",
            category="integration",
            volume=None,
            storage_provider="s3",
            storage_uri=stored_pdf.uri,
            storage_version_token=stored_pdf.version_token,
            storage_etag=stored_pdf.etag,
            storage_crc32c=stored_pdf.crc32c,
            sha256=sha256,
            content_length=len(payload),
            etag=None,
            last_modified=None,
            downloaded_at=instant,
            discovered_at=instant,
        )
        service = ExtractionService(
            settings=integration_settings,
            storage=storage,
            logger=logging.getLogger("minio-extraction-integration"),
        )
        first = _run(service.run([download]))
        second = _run(service.run([download]))
        forced = _run(service.run([download], force=True))

        assert first.extracted_count == 1
        assert first.successful_pages == 1
        assert first.empty_pages == 1
        assert second.unchanged_count == 1
        assert forced.extracted_count == 1
        assert forced.manifests[0] == first.manifests[0]

        pages_key = f"{root_prefix}/processed/pages/{document_id}/{sha256}/v1/pages.jsonl"
        version_key = f"{root_prefix}/extractions/{document_id}/{sha256}/v1.json"
        latest_key = f"{root_prefix}/extractions/{document_id}/latest.json"
        pages = _run(storage.read_artifact(pages_key, max_size_bytes=1024 * 1024))
        version = _run(storage.read_artifact(version_key, max_size_bytes=1024 * 1024))
        latest = _run(storage.read_artifact(latest_key, max_size_bytes=1024 * 1024))
        assert pages is not None and len(pages.splitlines()) == 2
        assert version is not None and latest is not None
        assert ExtractionManifest.model_validate_json(version) == first.manifests[0]
        assert ExtractionManifest.model_validate_json(latest) == first.manifests[0]

        chunking_service = ChunkingService(
            settings=integration_settings,
            storage=storage,
            logger=logging.getLogger("minio-chunking-integration"),
        )
        first_chunking = _run(chunking_service.run([first.manifests[0]]))
        second_chunking = _run(chunking_service.run([first.manifests[0]]))
        forced_chunking = _run(chunking_service.run([first.manifests[0]], force=True))

        assert first_chunking.chunked_count == 1
        assert first_chunking.chunked_pages == 1
        assert first_chunking.skipped_pages == 1
        assert first_chunking.chunk_count == 1
        assert second_chunking.unchanged_count == 1
        assert forced_chunking.chunked_count == 1
        assert forced_chunking.manifests[0] == first_chunking.manifests[0]

        chunks_key = f"{root_prefix}/processed/chunks/{document_id}/{sha256}/v1/v1/chunks.jsonl"
        chunk_version_key = f"{root_prefix}/chunking/{document_id}/{sha256}/v1/v1.json"
        chunk_latest_key = f"{root_prefix}/chunking/{document_id}/latest.json"
        chunks = _run(storage.read_artifact(chunks_key, max_size_bytes=1024 * 1024))
        chunk_version = _run(storage.read_artifact(chunk_version_key, max_size_bytes=1024 * 1024))
        chunk_latest = _run(storage.read_artifact(chunk_latest_key, max_size_bytes=1024 * 1024))
        assert chunks is not None and len(chunks.splitlines()) == 1
        assert chunk_version is not None and chunk_latest is not None
        assert ChunkingManifest.model_validate_json(chunk_version) == first_chunking.manifests[0]
        assert ChunkingManifest.model_validate_json(chunk_latest) == first_chunking.manifests[0]

        versions = client.list_object_versions(Bucket=bucket, Prefix=root_prefix)["Versions"]
        assert sum(item["Key"] == pages_key for item in versions) == 1
        assert sum(item["Key"] == version_key for item in versions) == 1
        assert sum(item["Key"] == chunks_key for item in versions) == 1
        assert sum(item["Key"] == chunk_version_key for item in versions) == 1
    finally:
        _delete_all_versions(client, bucket=bucket, prefix=root_prefix)


def _run(awaitable: Any) -> Any:
    import asyncio

    return asyncio.run(awaitable)


def _delete_all_versions(client: Any, *, bucket: str, prefix: str) -> None:
    key_marker: str | None = None
    version_marker: str | None = None
    while True:
        request: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if key_marker is not None:
            request["KeyMarker"] = key_marker
        if version_marker is not None:
            request["VersionIdMarker"] = version_marker
        response = client.list_object_versions(**request)
        objects = [
            {"Key": item["Key"], "VersionId": item["VersionId"]}
            for group in ("Versions", "DeleteMarkers")
            for item in response.get(group, [])
        ]
        if objects:
            client.delete_objects(
                Bucket=bucket,
                Delete={"Objects": objects, "Quiet": True},
            )
        if not response.get("IsTruncated"):
            return
        key_marker = response.get("NextKeyMarker")
        version_marker = response.get("NextVersionIdMarker")
