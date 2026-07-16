from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.discovery.service import DiscoveryService, DomainRateLimiter
from fauna_rag_scraper.models import PageResponse, ProbeResult, SourceConfig


class MapFetcher:
    def __init__(self, responses: dict[str, PageResponse | Exception]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    async def fetch(
        self,
        url: str,
        *,
        allowed_domains: list[str],
        timeout_seconds: float,
        before_attempt: Callable[[], Awaitable[None]] | None = None,
        max_attempts: int,
    ) -> PageResponse:
        if before_attempt is not None:
            await before_attempt()
        del allowed_domains, timeout_seconds, max_attempts
        self.calls.append(url)
        response = self.responses[url]
        if isinstance(response, Exception):
            raise response
        return response


class MapProbe:
    def __init__(self, responses: dict[str, ProbeResult | Exception]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    async def probe(
        self,
        url: str,
        *,
        allowed_domains: list[str],
        timeout_seconds: float,
        max_attempts: int,
        before_request: Callable[[str], Awaitable[None]] | None = None,
    ) -> ProbeResult:
        if before_request is not None:
            await before_request(url)
        del allowed_domains, timeout_seconds, max_attempts
        self.calls.append(url)
        response = self.responses[url]
        if isinstance(response, Exception):
            raise response
        return response


def _settings() -> ScraperSettings:
    return ScraperSettings.model_construct(
        app_env="test",
        log_level="INFO",
        concurrency=2,
        delay_seconds=0,
        timeout_seconds=1,
        max_attempts=3,
    )


def _read(fixture_dir: Path, name: str) -> str:
    return (fixture_dir / name).read_text(encoding="utf-8")


def _service(
    *,
    static: MapFetcher,
    browser: MapFetcher,
    logger: logging.Logger,
    probe: MapProbe | None = None,
) -> DiscoveryService:
    return DiscoveryService(
        settings=_settings(),
        static_fetcher=static,
        browser_fetcher=browser,
        document_probe=probe,
        logger=logger,
        rate_limiter=DomainRateLimiter(0),
        now=lambda: datetime(2026, 7, 11, tzinfo=UTC),
    )


def test_rate_limiter_applies_delay_per_domain() -> None:
    current_time = 10.0
    sleeps: list[float] = []

    def clock() -> float:
        return current_time

    async def sleep(seconds: float) -> None:
        nonlocal current_time
        sleeps.append(seconds)
        current_time += seconds

    async def exercise() -> None:
        nonlocal current_time
        limiter = DomainRateLimiter(2, clock=clock, sleep=sleep)
        await limiter.wait("https://www.gov.br/a")
        current_time += 0.5
        await limiter.wait("https://www.gov.br/b")
        await limiter.wait("https://example.org/a")

    asyncio.run(exercise())

    assert sleeps == [1.5]


def test_ambiguous_pdf_is_verified_with_lightweight_probe(
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    candidate_url = "https://www.gov.br/icmbio/download?id=123"
    static = MapFetcher(
        {
            start_url: PageResponse(
                body='<a href="/icmbio/download?id=123">Baixar relatório em PDF</a>',
                final_url=start_url,
                status_code=200,
            )
        }
    )
    probe = MapProbe(
        {
            candidate_url: ProbeResult(
                is_pdf=True,
                final_url="https://www.gov.br/icmbio/files/relatorio?id=123",
                status_code=200,
            )
        }
    )

    result = asyncio.run(
        _service(
            static=static,
            browser=MapFetcher({}),
            probe=probe,
            logger=quiet_logger,
        ).discover([source])
    )

    assert probe.calls == [candidate_url]
    assert len(result.documents) == 1
    assert result.documents[0].pdf_url.endswith("/icmbio/files/relatorio?id=123")


def test_static_documents_do_not_start_browser(
    fixture_dir: Path,
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    static = MapFetcher(
        {
            start_url: PageResponse(
                body=_read(fixture_dir, "icmbio_page.html"),
                final_url=start_url,
                status_code=200,
            )
        }
    )
    browser = MapFetcher({})

    result = asyncio.run(
        _service(static=static, browser=browser, logger=quiet_logger).discover([source])
    )

    assert result.processed_pages == 1
    assert len(result.documents) == 4
    assert result.browser_fallbacks == 0
    assert browser.calls == []


def test_javascript_page_with_static_documents_uses_browser_and_merges_results(
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    static_pdf_url = "https://www.gov.br/icmbio/volume-estatico.pdf"
    rendered_pdf_url = "https://www.gov.br/icmbio/volume-renderizado.pdf"
    static = MapFetcher(
        {
            start_url: PageResponse(
                body=(
                    f'<a href="{static_pdf_url}">Titulo estatico</a>'
                    '<div id="app"></div><script src="/app.js"></script>'
                ),
                final_url=start_url,
                status_code=200,
            )
        }
    )
    browser = MapFetcher(
        {
            start_url: PageResponse(
                body=(
                    f'<a href="{static_pdf_url}">Titulo renderizado</a>'
                    f'<a href="{rendered_pdf_url}">Novo documento</a>'
                ),
                final_url=start_url,
                status_code=200,
            )
        }
    )

    result = asyncio.run(
        _service(static=static, browser=browser, logger=quiet_logger).discover([source])
    )

    assert result.processed_pages == 1
    assert result.browser_fallbacks == 1
    assert browser.calls == [start_url]
    assert {document.pdf_url for document in result.documents} == {
        static_pdf_url,
        rendered_pdf_url,
    }
    static_document = next(
        document for document in result.documents if document.pdf_url == static_pdf_url
    )
    assert static_document.title == "Titulo renderizado"


def test_disabled_browser_fallback_preserves_static_documents_on_javascript_page(
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    static_pdf_url = "https://www.gov.br/icmbio/volume-estatico.pdf"
    source_without_browser = source.model_copy(update={"browser_fallback": False})
    static = MapFetcher(
        {
            start_url: PageResponse(
                body=(
                    f'<a href="{static_pdf_url}">Titulo estatico</a>'
                    '<div id="app"></div><script src="/app.js"></script>'
                ),
                final_url=start_url,
                status_code=200,
            )
        }
    )
    browser = MapFetcher({})

    result = asyncio.run(
        _service(static=static, browser=browser, logger=quiet_logger).discover(
            [source_without_browser]
        )
    )

    assert result.processed_pages == 1
    assert result.browser_fallbacks == 0
    assert [document.pdf_url for document in result.documents] == [static_pdf_url]
    assert browser.calls == []


def test_javascript_shell_uses_browser_fallback(
    fixture_dir: Path,
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    static = MapFetcher(
        {
            start_url: PageResponse(
                body=_read(fixture_dir, "js_shell.html"),
                final_url=start_url,
                status_code=200,
            )
        }
    )
    browser = MapFetcher(
        {
            start_url: PageResponse(
                body=_read(fixture_dir, "rendered.html"),
                final_url=start_url,
                status_code=200,
            )
        }
    )

    result = asyncio.run(
        _service(static=static, browser=browser, logger=quiet_logger).discover([source])
    )

    assert result.processed_pages == 1
    assert result.browser_fallbacks == 1
    assert [document.volume for document in result.documents] == ["peixes"]


def test_captcha_aborts_without_browser(
    fixture_dir: Path,
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    static = MapFetcher(
        {
            start_url: PageResponse(
                body=_read(fixture_dir, "captcha.html"),
                final_url=start_url,
                status_code=200,
            )
        }
    )
    browser = MapFetcher({})

    result = asyncio.run(
        _service(static=static, browser=browser, logger=quiet_logger).discover([source])
    )

    assert result.processed_pages == 0
    assert result.failed_pages == 1
    assert browser.calls == []


def test_external_redirect_is_rejected(
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    static = MapFetcher(
        {
            start_url: PageResponse(
                body="<html></html>",
                final_url="https://evil.example/redirect",
                status_code=200,
            )
        }
    )

    result = asyncio.run(
        _service(static=static, browser=MapFetcher({}), logger=quiet_logger).discover([source])
    )

    assert result.processed_pages == 0
    assert result.failed_pages == 1


def test_partial_failure_keeps_successful_results(
    fixture_dir: Path,
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    first_url = source.start_urls[0]
    second_url = "https://www.gov.br/icmbio/outra-pagina"
    source_with_two_pages = source.model_copy(update={"start_urls": [first_url, second_url]})
    static = MapFetcher(
        {
            first_url: PageResponse(
                body=_read(fixture_dir, "rendered.html"),
                final_url=first_url,
                status_code=200,
            ),
            second_url: TimeoutError("offline"),
        }
    )

    result = asyncio.run(
        _service(static=static, browser=MapFetcher({}), logger=quiet_logger).discover(
            [source_with_two_pages]
        )
    )

    assert result.processed_pages == 1
    assert result.failed_pages == 1
    assert len(result.documents) == 1


def test_marks_source_incomplete_when_document_count_is_below_minimum(
    fixture_dir: Path,
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    constrained_source = source.model_copy(update={"expected_min_documents": 2})
    static = MapFetcher(
        {
            start_url: PageResponse(
                body=_read(fixture_dir, "rendered.html"),
                final_url=start_url,
                status_code=200,
            )
        }
    )

    result = asyncio.run(
        _service(static=static, browser=MapFetcher({}), logger=quiet_logger).discover(
            [constrained_source]
        )
    )

    assert len(result.documents) == 1
    assert result.incomplete_sources == (source.id,)


def test_source_meeting_expected_minimum_is_complete(
    fixture_dir: Path,
    source: SourceConfig,
    quiet_logger: logging.Logger,
) -> None:
    start_url = source.start_urls[0]
    constrained_source = source.model_copy(update={"expected_min_documents": 4})
    static = MapFetcher(
        {
            start_url: PageResponse(
                body=_read(fixture_dir, "icmbio_page.html"),
                final_url=start_url,
                status_code=200,
            )
        }
    )

    result = asyncio.run(
        _service(static=static, browser=MapFetcher({}), logger=quiet_logger).discover(
            [constrained_source]
        )
    )

    assert len(result.documents) == 4
    assert result.incomplete_sources == ()
