"""Orquestração do download, idempotência e persistência."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.discovery.service import DomainRateLimiter
from fauna_rag_scraper.discovery.urls import require_allowed_url, sanitized_url
from fauna_rag_scraper.downloading.client import PdfDownloadClient
from fauna_rag_scraper.downloading.models import (
    DownloadManifest,
    DownloadResponse,
    DownloadRun,
)
from fauna_rag_scraper.identity import document_id_for
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.models import DiscoveredDocument, SourceConfig
from fauna_rag_scraper.storage.base import ArtifactStorage, StoredPdf


@dataclass(frozen=True, slots=True)
class _ItemResult:
    manifest: DownloadManifest | None = None
    downloaded: bool = False
    unchanged: bool = False
    error_code: str | None = None


class DownloadService:
    """Baixa cada documento e publica somente artefatos validados."""

    def __init__(
        self,
        *,
        settings: ScraperSettings,
        downloader: PdfDownloadClient,
        storage: ArtifactStorage,
        sources: list[SourceConfig],
        logger: logging.Logger,
        rate_limiter: DomainRateLimiter | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings
        self._downloader = downloader
        self._storage = storage
        self._sources = {source.id: source for source in sources}
        self._logger = logger
        self._rate_limiter = rate_limiter or DomainRateLimiter(settings.delay_seconds)
        self._now = now or (lambda: datetime.now(UTC))
        self._semaphore = asyncio.Semaphore(settings.concurrency)

    async def run(self, documents: list[DiscoveredDocument]) -> DownloadRun:
        outcomes = await asyncio.gather(
            *(self._process_document(document) for document in documents)
        )
        manifests = tuple(outcome.manifest for outcome in outcomes if outcome.manifest is not None)
        return DownloadRun(
            manifests=manifests,
            attempted_count=len(documents),
            downloaded_count=sum(outcome.downloaded for outcome in outcomes),
            unchanged_count=sum(outcome.unchanged for outcome in outcomes),
            failed_count=sum(outcome.error_code is not None for outcome in outcomes),
        )

    async def _process_document(self, document: DiscoveredDocument) -> _ItemResult:
        async with self._semaphore:
            temporary_path: Path | None = None
            try:
                source = self._source_for(document)
                self._validate_document(document, source)
                log_event(
                    self._logger,
                    logging.INFO,
                    "download_started",
                    document_id=document.document_id,
                    source_id=document.source_id,
                    url=sanitized_url(document.pdf_url),
                )

                previous_state = await self._storage.get_download_manifest(document.document_id)
                previous = previous_state.manifest if previous_state is not None else None
                expected_latest_version_token = (
                    previous_state.version_token if previous_state is not None else None
                )
                if previous is not None and (
                    previous.document_id != document.document_id
                    or previous.source_id != document.source_id
                    or previous.pdf_url != document.pdf_url
                ):
                    raise RuntimeError("manifesto anterior pertence a outro documento")

                response = await self._download(document, source, previous)
                temporary_path = response.temporary_path

                if response.status == "not_modified":
                    if previous is None:
                        raise RuntimeError("304 recebido sem manifesto anterior")
                    stored = await self._storage.get_pdf(
                        document.document_id,
                        previous.sha256,
                    )
                    if stored is not None:
                        _validate_stored_against_manifest(stored, previous)
                        manifest = self._build_manifest(
                            document=document,
                            response=response,
                            stored=stored,
                            sha256=previous.sha256,
                            content_length=previous.content_length,
                            downloaded_at=previous.downloaded_at,
                        )
                        await self._storage.upload_download_manifest(
                            manifest,
                            expected_latest_version_token=expected_latest_version_token,
                        )
                        self._log_unchanged(document, "conditional_request")
                        return _ItemResult(manifest=manifest, unchanged=True)

                    response = await self._download(document, source, None)
                    temporary_path = response.temporary_path

                _validate_complete_response(response)
                assert response.sha256 is not None
                assert response.crc32c is not None
                assert response.content_length is not None
                assert response.temporary_path is not None

                stored = await self._storage.get_pdf(document.document_id, response.sha256)
                if stored is None:
                    stored = await self._storage.upload_pdf(
                        document_id=document.document_id,
                        sha256=response.sha256,
                        crc32c=response.crc32c,
                        content_length=response.content_length,
                        path=response.temporary_path,
                        metadata={"source_id": document.source_id},
                    )
                elif stored.size != response.content_length or stored.crc32c != response.crc32c:
                    raise RuntimeError("objeto armazenado diverge do PDF baixado")

                if previous is not None and previous.sha256 == response.sha256:
                    same_content = True
                    downloaded_at = previous.downloaded_at
                else:
                    same_content = False
                    downloaded_at = self._now()
                manifest = self._build_manifest(
                    document=document,
                    response=response,
                    stored=stored,
                    sha256=response.sha256,
                    content_length=response.content_length,
                    downloaded_at=downloaded_at,
                )
                await self._storage.upload_download_manifest(
                    manifest,
                    expected_latest_version_token=expected_latest_version_token,
                )

                if same_content:
                    self._log_unchanged(document, "sha256")
                    return _ItemResult(manifest=manifest, unchanged=True)

                log_event(
                    self._logger,
                    logging.INFO,
                    "download_completed",
                    document_id=document.document_id,
                    source_id=document.source_id,
                    content_length=manifest.content_length,
                    sha256=manifest.sha256,
                    storage_uri=manifest.storage_uri,
                )
                return _ItemResult(manifest=manifest, downloaded=True)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                log_event(
                    self._logger,
                    logging.ERROR,
                    "download_failed",
                    document_id=document.document_id,
                    source_id=document.source_id,
                    error_code=type(error).__name__,
                )
                return _ItemResult(error_code=type(error).__name__)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    async def _download(
        self,
        document: DiscoveredDocument,
        source: SourceConfig,
        previous: DownloadManifest | None,
    ) -> DownloadResponse:
        return await self._downloader.download(
            url=document.pdf_url,
            allowed_domains=source.allowed_domains,
            previous_manifest=previous,
            before_request=lambda url: self._rate_limiter.wait(url),
        )

    def _source_for(self, document: DiscoveredDocument) -> SourceConfig:
        source = self._sources.get(document.source_id)
        if source is None:
            raise RuntimeError("source_id não está cadastrado em sources.yaml")
        return source

    @staticmethod
    def _validate_document(
        document: DiscoveredDocument,
        source: SourceConfig,
    ) -> None:
        source_page_url = require_allowed_url(
            document.source_page_url,
            source.allowed_domains,
        )
        pdf_url = require_allowed_url(document.pdf_url, source.allowed_domains)
        if source_page_url != document.source_page_url or pdf_url != document.pdf_url:
            raise RuntimeError("documento contém URL não canônica")
        if document.document_id != document_id_for(document.source_id, pdf_url):
            raise RuntimeError("document_id não corresponde à URL canônica")
        if document.publisher != source.publisher or document.category != source.category:
            raise RuntimeError("metadados do documento divergem da fonte cadastrada")

    def _build_manifest(
        self,
        *,
        document: DiscoveredDocument,
        response: DownloadResponse,
        stored: StoredPdf,
        sha256: str,
        content_length: int,
        downloaded_at: datetime,
    ) -> DownloadManifest:
        return DownloadManifest(
            schema_version=2,
            document_id=document.document_id,
            source_id=document.source_id,
            title=document.title,
            publisher=document.publisher,
            source_page_url=document.source_page_url,
            pdf_url=document.pdf_url,
            resolved_pdf_url=response.final_url,
            category=document.category,
            volume=document.volume,
            storage_provider=stored.provider,
            storage_uri=stored.uri,
            storage_version_token=stored.version_token,
            storage_etag=stored.etag,
            storage_crc32c=stored.crc32c,
            sha256=sha256,
            content_length=content_length,
            etag=response.etag,
            last_modified=response.last_modified,
            discovered_at=document.discovered_at,
            downloaded_at=downloaded_at,
        )

    def _log_unchanged(self, document: DiscoveredDocument, reason: str) -> None:
        log_event(
            self._logger,
            logging.INFO,
            "download_not_modified",
            document_id=document.document_id,
            source_id=document.source_id,
            reason=reason,
        )


def _validate_complete_response(response: DownloadResponse) -> None:
    if (
        response.status != "downloaded"
        or response.temporary_path is None
        or response.sha256 is None
        or response.crc32c is None
        or response.content_length is None
    ):
        raise RuntimeError("resposta de download incompleta")


def _validate_stored_against_manifest(
    stored: StoredPdf,
    manifest: DownloadManifest,
) -> None:
    if (
        stored.provider != manifest.storage_provider
        or stored.uri != manifest.storage_uri
        or stored.size != manifest.content_length
        or stored.crc32c != manifest.storage_crc32c
        or stored.version_token != manifest.storage_version_token
    ):
        raise RuntimeError("objeto armazenado diverge do manifesto anterior")
