"""Orquestração concorrente e responsável da descoberta."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from urllib.parse import urlsplit
from uuid import uuid4

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.discovery.clients import (
    DocumentProbe,
    HttpxDocumentProbe,
    PageFetcher,
)
from fauna_rag_scraper.discovery.extractor import (
    detect_block_reason,
    extract_documents,
    extract_probe_candidates,
    requires_javascript,
)
from fauna_rag_scraper.discovery.urls import (
    require_allowed_url,
    sanitized_url,
)
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.models import (
    DiscoveredDocument,
    DiscoveryRun,
    PageOutcome,
    PageResponse,
    SourceConfig,
)


class DomainRateLimiter:
    """Garante intervalo mínimo entre inícios de requisição por domínio."""

    def __init__(
        self,
        delay_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._delay_seconds = delay_seconds
        self._clock = clock
        self._sleep = sleep
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_started: dict[str, float] = {}

    async def wait(self, url: str) -> None:
        hostname = urlsplit(url).hostname or ""
        lock = self._locks.setdefault(hostname, asyncio.Lock())
        async with lock:
            last_started = self._last_started.get(hostname)
            if last_started is not None:
                remaining = self._delay_seconds - (self._clock() - last_started)
                if remaining > 0:
                    await self._sleep(remaining)
            self._last_started[hostname] = self._clock()


class DiscoveryService:
    """Executa HTTP primeiro e usa browser somente para shells JavaScript."""

    def __init__(
        self,
        *,
        settings: ScraperSettings,
        static_fetcher: PageFetcher,
        browser_fetcher: PageFetcher,
        logger: logging.Logger,
        document_probe: DocumentProbe | None = None,
        rate_limiter: DomainRateLimiter | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings
        self._static_fetcher = static_fetcher
        self._browser_fetcher = browser_fetcher
        self._document_probe = document_probe or HttpxDocumentProbe()
        self._logger = logger
        self._rate_limiter = rate_limiter or DomainRateLimiter(settings.delay_seconds)
        self._now = now or (lambda: datetime.now(UTC))
        self._semaphore = asyncio.Semaphore(settings.concurrency)
        self._run_id = str(uuid4())

    async def discover(self, sources: list[SourceConfig]) -> DiscoveryRun:
        discovered_at = self._now()
        tasks = [
            self._discover_page(
                source=source,
                source_order=source_order,
                start_url=start_url,
                url_order=url_order,
                discovered_at=discovered_at,
            )
            for source_order, source in enumerate(sources)
            for url_order, start_url in enumerate(source.start_urls)
        ]
        outcomes = await asyncio.gather(*tasks)

        documents: list[DiscoveredDocument] = []
        seen_pdf_urls: set[str] = set()
        source_pdf_urls = [set[str]() for _source in sources]
        for outcome in sorted(outcomes, key=lambda item: (item.source_order, item.url_order)):
            for document in sorted(outcome.documents, key=lambda item: item.pdf_url):
                source_pdf_urls[outcome.source_order].add(document.pdf_url)
                if document.pdf_url not in seen_pdf_urls:
                    seen_pdf_urls.add(document.pdf_url)
                    documents.append(document)

        incomplete_sources: list[str] = []
        for source_order, source in enumerate(sources):
            expected_minimum = source.expected_min_documents
            document_count = len(source_pdf_urls[source_order])
            if expected_minimum is None or document_count >= expected_minimum:
                continue
            incomplete_sources.append(source.id)
            log_event(
                self._logger,
                logging.ERROR,
                "discovery_source_incomplete",
                run_id=self._run_id,
                source_id=source.id,
                document_count=document_count,
                expected_min_documents=expected_minimum,
            )
        return DiscoveryRun(
            documents=tuple(documents),
            processed_pages=sum(outcome.processed for outcome in outcomes),
            failed_pages=sum(not outcome.processed for outcome in outcomes),
            browser_fallbacks=sum(outcome.used_browser for outcome in outcomes),
            incomplete_sources=tuple(incomplete_sources),
        )

    async def _discover_page(
        self,
        *,
        source: SourceConfig,
        source_order: int,
        start_url: str,
        url_order: int,
        discovered_at: datetime,
    ) -> PageOutcome:
        browser_started = False
        async with self._semaphore:
            log_event(
                self._logger,
                logging.INFO,
                "discovery_started",
                run_id=self._run_id,
                source_id=source.id,
                url=sanitized_url(start_url),
            )
            try:
                static_page = await self._fetch(
                    self._static_fetcher,
                    start_url,
                    source.allowed_domains,
                )
                validated_static = self._validate_page(static_page, source)
                log_event(
                    self._logger,
                    logging.INFO,
                    "static_fetch_completed",
                    run_id=self._run_id,
                    source_id=source.id,
                    status_code=validated_static.status_code,
                    url=sanitized_url(validated_static.final_url),
                )
                block_reason = _page_block_reason(validated_static)
                if block_reason is not None:
                    return self._failed_outcome(
                        source,
                        source_order,
                        url_order,
                        block_reason,
                    )

                documents = await self._extract_page_documents(
                    page=validated_static,
                    source=source,
                    discovered_at=discovered_at,
                )
                if not requires_javascript(validated_static.body):
                    return self._successful_outcome(
                        source,
                        source_order,
                        url_order,
                        documents,
                        used_browser=False,
                    )

                if not source.browser_fallback:
                    return self._successful_outcome(
                        source,
                        source_order,
                        url_order,
                        documents,
                        used_browser=False,
                    )

                browser_started = True
                log_event(
                    self._logger,
                    logging.INFO,
                    "browser_fallback_started",
                    run_id=self._run_id,
                    source_id=source.id,
                )
                browser_page = await self._fetch(
                    self._browser_fetcher,
                    validated_static.final_url,
                    source.allowed_domains,
                )
                validated_browser = self._validate_page(browser_page, source)
                log_event(
                    self._logger,
                    logging.INFO,
                    "browser_fetch_completed",
                    run_id=self._run_id,
                    source_id=source.id,
                    status_code=validated_browser.status_code,
                    url=sanitized_url(validated_browser.final_url),
                )
                browser_block_reason = _page_block_reason(validated_browser)
                if browser_block_reason is not None:
                    return self._failed_outcome(
                        source,
                        source_order,
                        url_order,
                        browser_block_reason,
                        used_browser=True,
                    )

                rendered_documents = await self._extract_page_documents(
                    page=validated_browser,
                    source=source,
                    discovered_at=discovered_at,
                )
                documents_by_url = {document.pdf_url: document for document in documents}
                documents_by_url.update(
                    {document.pdf_url: document for document in rendered_documents}
                )
                return self._successful_outcome(
                    source,
                    source_order,
                    url_order,
                    list(documents_by_url.values()),
                    used_browser=True,
                )
            except asyncio.CancelledError:
                raise
            except Exception as error:
                return self._failed_outcome(
                    source,
                    source_order,
                    url_order,
                    type(error).__name__,
                    used_browser=browser_started,
                )

    async def _fetch(
        self,
        fetcher: PageFetcher,
        url: str,
        allowed_domains: list[str],
    ) -> PageResponse:
        return await fetcher.fetch(
            url,
            allowed_domains=allowed_domains,
            timeout_seconds=self._settings.timeout_seconds,
            max_attempts=self._settings.max_attempts,
            before_attempt=lambda: self._rate_limiter.wait(url),
        )

    async def _extract_page_documents(
        self,
        *,
        page: PageResponse,
        source: SourceConfig,
        discovered_at: datetime,
    ) -> list[DiscoveredDocument]:
        verified_pdf_urls: dict[str, str] = {}
        candidates = extract_probe_candidates(
            html=page.body,
            page_url=page.final_url,
            source=source,
        )
        for candidate_url in candidates:
            try:
                result = await self._document_probe.probe(
                    candidate_url,
                    allowed_domains=source.allowed_domains,
                    timeout_seconds=self._settings.timeout_seconds,
                    max_attempts=self._settings.max_attempts,
                    before_request=lambda url: self._rate_limiter.wait(url),
                )
                final_url = require_allowed_url(result.final_url, source.allowed_domains)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                log_event(
                    self._logger,
                    logging.WARNING,
                    "document_probe_failed",
                    run_id=self._run_id,
                    source_id=source.id,
                    url=sanitized_url(candidate_url),
                    error_type=type(error).__name__,
                )
                continue

            log_event(
                self._logger,
                logging.INFO,
                "document_probe_completed",
                run_id=self._run_id,
                source_id=source.id,
                status_code=result.status_code,
                is_pdf=result.is_pdf,
                url=sanitized_url(final_url),
            )
            if result.is_pdf:
                verified_pdf_urls[candidate_url] = final_url

        return extract_documents(
            html=page.body,
            page_url=page.final_url,
            source=source,
            discovered_at=discovered_at,
            verified_pdf_urls=verified_pdf_urls,
        )

    @staticmethod
    def _validate_page(page: PageResponse, source: SourceConfig) -> PageResponse:
        final_url = require_allowed_url(page.final_url, source.allowed_domains)
        return PageResponse(
            body=page.body,
            final_url=final_url,
            status_code=page.status_code,
            headers=page.headers,
        )

    def _successful_outcome(
        self,
        source: SourceConfig,
        source_order: int,
        url_order: int,
        documents: list[DiscoveredDocument],
        *,
        used_browser: bool,
    ) -> PageOutcome:
        log_event(
            self._logger,
            logging.INFO,
            "discovery_completed",
            run_id=self._run_id,
            source_id=source.id,
            document_count=len(documents),
            browser_used=used_browser,
        )
        return PageOutcome(
            source_order=source_order,
            url_order=url_order,
            documents=tuple(documents),
            processed=True,
            used_browser=used_browser,
        )

    def _failed_outcome(
        self,
        source: SourceConfig,
        source_order: int,
        url_order: int,
        error_code: str,
        *,
        used_browser: bool = False,
    ) -> PageOutcome:
        log_event(
            self._logger,
            logging.ERROR,
            "discovery_failed",
            run_id=self._run_id,
            source_id=source.id,
            error_code=error_code,
            browser_used=used_browser,
        )
        return PageOutcome(
            source_order=source_order,
            url_order=url_order,
            processed=False,
            used_browser=used_browser,
            error_code=error_code,
        )


def _page_block_reason(page: PageResponse) -> str | None:
    if page.status_code in {401, 403}:
        return f"http_{page.status_code}"
    if not 200 <= page.status_code <= 299:
        return f"http_{page.status_code}"
    return detect_block_reason(page.body)
