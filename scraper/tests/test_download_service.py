from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.downloading.models import (
    DownloadManifest,
    DownloadResponse,
)
from fauna_rag_scraper.downloading.service import DownloadService
from fauna_rag_scraper.identity import document_id_for
from fauna_rag_scraper.models import DiscoveredDocument, SourceConfig
from fauna_rag_scraper.storage.base import StoredDownloadManifest, StoredPdf

DOCUMENT_URL = "https://www.gov.br/icmbio/documento.pdf"
DOCUMENT_ID = document_id_for("fonte", DOCUMENT_URL)


class FakeDownloader:
    def __init__(self, responses: list[DownloadResponse]) -> None:
        self.responses = responses
        self.calls = 0

    async def download(self, **_kwargs: object) -> DownloadResponse:
        response = self.responses[self.calls]
        self.calls += 1
        return response


class FakeStorage:
    def __init__(
        self,
        *,
        previous: DownloadManifest | None = None,
        stored: StoredPdf | None = None,
    ) -> None:
        self.previous = previous
        self.stored = stored
        self.events: list[str] = []

    async def get_download_manifest(
        self,
        document_id: str,
    ) -> StoredDownloadManifest | None:
        self.events.append("get_manifest")
        if self.previous is None:
            return None
        return StoredDownloadManifest(
            manifest=self.previous,
            version_token="3",
        )

    async def get_pdf(self, document_id: str, sha256: str) -> StoredPdf | None:
        self.events.append("get_pdf")
        return self.stored

    def pdf_uri(self, document_id: str, sha256: str) -> str:
        return "gs://bucket/raw/document.pdf"

    async def upload_pdf(
        self,
        *,
        document_id: str,
        sha256: str,
        crc32c: str,
        content_length: int,
        path: Path,
        metadata: dict[str, str],
    ) -> StoredPdf:
        self.events.append("upload_pdf")
        self.stored = StoredPdf(
            provider="gcs",
            uri="gs://bucket/raw/document.pdf",
            size=content_length,
            crc32c=crc32c,
            version_token="1",
            etag="gcs-etag",
        )
        return self.stored

    async def upload_download_manifest(
        self,
        manifest: DownloadManifest,
        *,
        expected_latest_version_token: str | None = None,
    ) -> None:
        self.events.append("upload_manifest")
        assert expected_latest_version_token in {None, "3"}
        self.previous = manifest


def _settings() -> ScraperSettings:
    return ScraperSettings.model_construct(
        app_env="test",
        log_level="INFO",
        concurrency=1,
        delay_seconds=0,
        timeout_seconds=5,
        max_attempts=3,
        artifact_storage_backend="s3",
        storage_bucket="bucket",
        storage_raw_prefix="raw",
        storage_download_manifest_prefix="manifests/downloads",
        storage_timeout_seconds=30,
        s3_endpoint_url="http://127.0.0.1:9000",
        s3_region_name="us-east-1",
        pdf_max_size_bytes=1024,
        pdf_download_chunk_size_bytes=128,
        download_temp_directory=Path("unused"),
    )


def _source() -> SourceConfig:
    return SourceConfig(
        id="fonte",
        name="Fonte",
        publisher="ICMBio",
        category="teste",
        allowed_domains=["www.gov.br"],
        start_urls=["https://www.gov.br/icmbio"],
    )


def _document() -> DiscoveredDocument:
    return DiscoveredDocument(
        schema_version=1,
        document_id=DOCUMENT_ID,
        source_id="fonte",
        title="Documento",
        publisher="ICMBio",
        source_page_url="https://www.gov.br/icmbio/pagina",
        pdf_url=DOCUMENT_URL,
        anchor_text="Documento",
        category="teste",
        volume=None,
        discovered_at=datetime(2026, 7, 11, tzinfo=UTC),
    )


def _response(path: Path) -> DownloadResponse:
    path.write_bytes(b"%PDF-test")
    return DownloadResponse(
        status="downloaded",
        status_code=200,
        final_url=DOCUMENT_URL,
        temporary_path=path,
        sha256="a" * 64,
        crc32c="AAAAAA==",
        content_length=9,
        etag='"source"',
    )


def _logger() -> logging.Logger:
    logger = logging.getLogger("download-service-tests")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger


def test_uploads_pdf_before_manifest_and_removes_temporary_file(tmp_path: Path) -> None:
    temporary = tmp_path / "download.pdf"
    storage = FakeStorage()
    service = DownloadService(
        settings=_settings(),
        downloader=FakeDownloader([_response(temporary)]),
        storage=storage,
        sources=[_source()],
        logger=_logger(),
    )

    result = asyncio.run(service.run([_document()]))

    assert result.downloaded_count == 1
    assert result.failed_count == 0
    assert storage.events == ["get_manifest", "get_pdf", "upload_pdf", "upload_manifest"]
    assert not temporary.exists()


def test_304_reuses_integral_object_and_refreshes_latest_manifest() -> None:
    previous = _previous_manifest()
    stored = StoredPdf(
        provider=previous.storage_provider,
        uri=previous.storage_uri,
        size=previous.content_length,
        crc32c=previous.storage_crc32c,
        version_token=previous.storage_version_token,
        etag=previous.storage_etag,
    )
    response = DownloadResponse(
        status="not_modified",
        status_code=304,
        final_url=previous.resolved_pdf_url,
        etag=previous.etag,
        last_modified=previous.last_modified,
    )
    storage = FakeStorage(previous=previous, stored=stored)
    service = DownloadService(
        settings=_settings(),
        downloader=FakeDownloader([response]),
        storage=storage,
        sources=[_source()],
        logger=_logger(),
    )

    result = asyncio.run(service.run([_document()]))

    assert result.unchanged_count == 1
    assert result.failed_count == 0
    assert storage.events == ["get_manifest", "get_pdf", "upload_manifest"]


def test_unknown_source_fails_before_network() -> None:
    document = _document().model_copy(update={"source_id": "desconhecida"})
    downloader = FakeDownloader([])
    service = DownloadService(
        settings=_settings(),
        downloader=downloader,
        storage=FakeStorage(),
        sources=[_source()],
        logger=_logger(),
    )

    result = asyncio.run(service.run([document]))

    assert result.failed_count == 1
    assert downloader.calls == 0


def _previous_manifest() -> DownloadManifest:
    return DownloadManifest(
        schema_version=2,
        document_id=DOCUMENT_ID,
        source_id="fonte",
        title="Documento",
        publisher="ICMBio",
        source_page_url="https://www.gov.br/icmbio/pagina",
        pdf_url=DOCUMENT_URL,
        resolved_pdf_url=DOCUMENT_URL,
        category="teste",
        volume=None,
        storage_provider="gcs",
        storage_uri="gs://bucket/raw/document.pdf",
        storage_version_token="1",
        storage_etag="gcs-etag",
        storage_crc32c="AAAAAA==",
        sha256="a" * 64,
        content_length=9,
        etag='"source"',
        last_modified=None,
        discovered_at=datetime(2026, 7, 11, tzinfo=UTC),
        downloaded_at=datetime(2026, 7, 11, tzinfo=UTC),
    )


def test_304_with_missing_object_repairs_storage_by_redownloading(
    tmp_path: Path,
) -> None:
    previous = _previous_manifest()
    not_modified = DownloadResponse(
        status="not_modified",
        status_code=304,
        final_url=previous.resolved_pdf_url,
        etag=previous.etag,
        last_modified=previous.last_modified,
    )
    temporary = tmp_path / "repair.pdf"
    storage = FakeStorage(previous=previous)
    downloader = FakeDownloader([not_modified, _response(temporary)])
    service = DownloadService(
        settings=_settings(),
        downloader=downloader,
        storage=storage,
        sources=[_source()],
        logger=_logger(),
    )

    result = asyncio.run(service.run([_document()]))

    assert result.unchanged_count == 1
    assert result.failed_count == 0
    assert downloader.calls == 2
    assert storage.events == [
        "get_manifest",
        "get_pdf",
        "get_pdf",
        "upload_pdf",
        "upload_manifest",
    ]
    assert not temporary.exists()


def test_same_hash_reuses_existing_pdf_without_upload(tmp_path: Path) -> None:
    previous = _previous_manifest()
    stored = StoredPdf(
        provider=previous.storage_provider,
        uri=previous.storage_uri,
        size=previous.content_length,
        crc32c=previous.storage_crc32c,
        version_token=previous.storage_version_token,
        etag=previous.storage_etag,
    )
    temporary = tmp_path / "same.pdf"
    storage = FakeStorage(previous=previous, stored=stored)
    service = DownloadService(
        settings=_settings(),
        downloader=FakeDownloader([_response(temporary)]),
        storage=storage,
        sources=[_source()],
        logger=_logger(),
    )

    result = asyncio.run(service.run([_document()]))

    assert result.unchanged_count == 1
    assert result.failed_count == 0
    assert "upload_pdf" not in storage.events
    assert storage.events == ["get_manifest", "get_pdf", "upload_manifest"]
    assert not temporary.exists()


def test_corrupt_existing_pdf_fails_and_removes_temporary_file(
    tmp_path: Path,
) -> None:
    temporary = tmp_path / "corrupt.pdf"
    storage = FakeStorage(
        stored=StoredPdf(
            provider="gcs",
            uri="gs://bucket/raw/document.pdf",
            size=10,
            crc32c="AAAAAA==",
            version_token="1",
            etag="gcs-etag",
        )
    )
    service = DownloadService(
        settings=_settings(),
        downloader=FakeDownloader([_response(temporary)]),
        storage=storage,
        sources=[_source()],
        logger=_logger(),
    )

    result = asyncio.run(service.run([_document()]))

    assert result.failed_count == 1
    assert "upload_manifest" not in storage.events
    assert not temporary.exists()


def test_document_cannot_use_domain_from_another_source() -> None:
    other_source = SourceConfig(
        id="outra",
        name="Outra",
        publisher="Outro",
        category="teste",
        allowed_domains=["evil.example"],
        start_urls=["https://evil.example/inicio"],
    )
    document = _document().model_copy(update={"pdf_url": "https://evil.example/documento.pdf"})
    downloader = FakeDownloader([])
    service = DownloadService(
        settings=_settings(),
        downloader=downloader,
        storage=FakeStorage(),
        sources=[_source(), other_source],
        logger=_logger(),
    )

    result = asyncio.run(service.run([document]))

    assert result.failed_count == 1
    assert downloader.calls == 0


def test_rejects_previous_manifest_for_different_pdf_url() -> None:
    previous = _previous_manifest().model_copy(
        update={"pdf_url": "https://www.gov.br/icmbio/outro.pdf"}
    )
    downloader = FakeDownloader([])
    service = DownloadService(
        settings=_settings(),
        downloader=downloader,
        storage=FakeStorage(previous=previous),
        sources=[_source()],
        logger=_logger(),
    )

    result = asyncio.run(service.run([_document()]))

    assert result.failed_count == 1
    assert downloader.calls == 0


def test_rejects_metadata_that_disagrees_with_source_config() -> None:
    document = _document().model_copy(update={"publisher": "Editado"})
    downloader = FakeDownloader([])
    service = DownloadService(
        settings=_settings(),
        downloader=downloader,
        storage=FakeStorage(),
        sources=[_source()],
        logger=_logger(),
    )

    result = asyncio.run(service.run([document]))

    assert result.failed_count == 1
    assert downloader.calls == 0
