"""Clientes de rede de produção, isolados para permitir testes sem rede."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, Protocol

from fauna_rag_scraper.discovery.urls import (
    UrlPolicyError,
    normalize_url,
    require_allowed_url,
)
from fauna_rag_scraper.models import PageResponse, ProbeResult

if TYPE_CHECKING:
    from patchright.async_api import Route

_RETRYABLE_STATUS = {0, 408, 425, 429}
_CONTENT_DISPOSITION_PDF = re.compile(r"filename\*?\s*=.*\.pdf(?:[\"';\s]|$)", re.IGNORECASE)
AttemptHook = Callable[[], Awaitable[None]]
RequestHook = Callable[[str], Awaitable[None]]
_REDIRECT_STATUS = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 5


class _StatusResult(Protocol):
    @property
    def status_code(self) -> int: ...


class FetchError(RuntimeError):
    """Falha de transporte após as tentativas permitidas."""


class PageFetcher(Protocol):
    async def fetch(
        self,
        url: str,
        *,
        allowed_domains: list[str],
        timeout_seconds: float,
        max_attempts: int,
        before_attempt: AttemptHook | None = None,
    ) -> PageResponse:
        """Obtém uma página e retorna uma representação local."""
        ...


class DocumentProbe(Protocol):
    async def probe(
        self,
        url: str,
        *,
        allowed_domains: list[str],
        timeout_seconds: float,
        max_attempts: int,
        before_request: RequestHook | None = None,
    ) -> ProbeResult:
        """Inspeciona um candidato sem persistir nem carregar o arquivo inteiro."""
        ...


class ScraplingStaticFetcher:
    """HTTP assíncrono com Scrapling e backoff exponencial local."""

    def __init__(
        self,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._sleep = sleep

    async def fetch(
        self,
        url: str,
        *,
        allowed_domains: list[str],
        timeout_seconds: float,
        max_attempts: int,
        before_attempt: AttemptHook | None = None,
    ) -> PageResponse:
        require_allowed_url(url, allowed_domains)

        async def operation() -> PageResponse:
            from scrapling.fetchers import AsyncFetcher

            current_url = require_allowed_url(url, allowed_domains)
            for redirect_count in range(_MAX_REDIRECTS + 1):
                page = await AsyncFetcher.get(
                    current_url,
                    timeout=timeout_seconds,
                    retries=1,  # Scrapling 0.4.10: uma tentativa total, sem retry interno.
                    follow_redirects=False,
                    stealthy_headers=True,
                )
                response = _scrapling_response(page)
                response_url = require_allowed_url(response.final_url, allowed_domains)
                validated_response = PageResponse(
                    body=response.body,
                    final_url=response_url,
                    status_code=response.status_code,
                    headers=response.headers,
                )
                if response.status_code not in _REDIRECT_STATUS:
                    return validated_response
                current_url = _redirect_target_from_values(
                    base_url=response_url,
                    headers=response.headers,
                    allowed_domains=allowed_domains,
                    redirect_count=redirect_count,
                )
            raise FetchError("fluxo de redirecionamento inválido")

        return await _with_retries(
            operation,
            max_attempts=max_attempts,
            sleep=self._sleep,
            before_attempt=before_attempt,
        )


class PatchrightBrowserFetcher:
    """Fallback Chromium com Patchright, importado somente quando necessário."""

    def __init__(
        self,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._sleep = sleep

    async def fetch(
        self,
        url: str,
        *,
        allowed_domains: list[str],
        timeout_seconds: float,
        max_attempts: int,
        before_attempt: AttemptHook | None = None,
    ) -> PageResponse:
        require_allowed_url(url, allowed_domains)

        async def operation() -> PageResponse:
            from patchright.async_api import TimeoutError as PatchrightTimeoutError
            from patchright.async_api import async_playwright

            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(headless=True)
                context = await browser.new_context(service_workers="block")
                try:
                    page = await context.new_page()
                    navigation_final_url: str | None = None

                    async def handle_route(route: Route) -> None:
                        nonlocal navigation_final_url
                        final_url = await _route_browser_request(
                            route,
                            allowed_domains=allowed_domains,
                            timeout_seconds=timeout_seconds,
                        )
                        is_navigation_request = getattr(
                            route.request,
                            "is_navigation_request",
                            None,
                        )
                        if (
                            final_url is not None
                            and callable(is_navigation_request)
                            and is_navigation_request()
                        ):
                            navigation_final_url = final_url

                    await page.route("**/*", handle_route)
                    response = await page.goto(
                        url,
                        wait_until="domcontentloaded",
                        timeout=timeout_seconds * 1000,
                    )
                    try:
                        await page.wait_for_load_state(
                            "networkidle",
                            timeout=min(timeout_seconds * 1000, 5_000),
                        )
                    except PatchrightTimeoutError:
                        pass
                    body = await page.content()
                    headers = await response.all_headers() if response is not None else {}
                    status = response.status if response is not None else 0
                    return PageResponse(
                        body=body,
                        final_url=require_allowed_url(
                            navigation_final_url or page.url,
                            allowed_domains,
                        ),
                        status_code=status,
                        headers={str(key): str(value) for key, value in headers.items()},
                    )
                finally:
                    try:
                        await context.close()
                    finally:
                        await browser.close()

        return await _with_retries(
            operation,
            max_attempts=max_attempts,
            sleep=self._sleep,
            before_attempt=before_attempt,
        )


class HttpxDocumentProbe:
    """HEAD seguido, quando necessário, por GET streaming com Range."""

    def __init__(
        self,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._sleep = sleep

    async def probe(
        self,
        url: str,
        *,
        allowed_domains: list[str],
        timeout_seconds: float,
        max_attempts: int,
        before_request: RequestHook | None = None,
    ) -> ProbeResult:
        async def operation() -> ProbeResult:
            import httpx

            headers = {"User-Agent": "FaunaRAGBrasil/0.1 (document-discovery)"}
            async with httpx.AsyncClient(
                timeout=timeout_seconds,
                follow_redirects=False,
                headers=headers,
            ) as client:
                head = await self._head(
                    client=client,
                    url=url,
                    allowed_domains=allowed_domains,
                    before_request=before_request,
                )
                head_result = ProbeResult(
                    is_pdf=200 <= head.status_code <= 299 and _headers_indicate_pdf(head.headers),
                    final_url=str(head.url),
                    status_code=head.status_code,
                )
                if head_result.is_pdf or _is_retryable_status(head.status_code):
                    return head_result
                if not (200 <= head.status_code <= 299 or head.status_code in {405, 501}):
                    return head_result

                return await self._get_signature(
                    client=client,
                    url=str(head.url),
                    allowed_domains=allowed_domains,
                    before_request=before_request,
                )

        return await _with_retries(
            operation,
            max_attempts=max_attempts,
            sleep=self._sleep,
        )

    async def _head(
        self,
        *,
        client: Any,
        url: str,
        allowed_domains: list[str],
        before_request: RequestHook | None,
    ) -> Any:
        current_url = require_allowed_url(url, allowed_domains)
        for redirect_count in range(_MAX_REDIRECTS + 1):
            if before_request is not None:
                await before_request(current_url)
            response = await client.head(current_url)
            require_allowed_url(str(response.url), allowed_domains)
            if response.status_code not in _REDIRECT_STATUS:
                return response
            current_url = _redirect_target(
                response=response,
                allowed_domains=allowed_domains,
                redirect_count=redirect_count,
            )
        raise FetchError("fluxo de redirecionamento inválido")

    async def _get_signature(
        self,
        *,
        client: Any,
        url: str,
        allowed_domains: list[str],
        before_request: RequestHook | None,
    ) -> ProbeResult:
        current_url = require_allowed_url(url, allowed_domains)
        for redirect_count in range(_MAX_REDIRECTS + 1):
            if before_request is not None:
                await before_request(current_url)
            async with client.stream(
                "GET",
                current_url,
                headers={"Range": "bytes=0-4"},
            ) as response:
                response_url = require_allowed_url(str(response.url), allowed_domains)
                if response.status_code in _REDIRECT_STATUS:
                    current_url = _redirect_target(
                        response=response,
                        allowed_domains=allowed_domains,
                        redirect_count=redirect_count,
                    )
                    continue

                signature = b""
                async for chunk in response.aiter_raw(chunk_size=5):
                    signature += chunk[: 5 - len(signature)]
                    if len(signature) >= 5:
                        break
                return ProbeResult(
                    is_pdf=200 <= response.status_code <= 299
                    and (_headers_indicate_pdf(response.headers) or signature.startswith(b"%PDF-")),
                    final_url=response_url,
                    status_code=response.status_code,
                )
        raise FetchError("fluxo de redirecionamento inválido")


def _redirect_target(
    *,
    response: Any,
    allowed_domains: list[str],
    redirect_count: int,
) -> str:
    return _redirect_target_from_values(
        base_url=str(response.url),
        headers=response.headers,
        allowed_domains=allowed_domains,
        redirect_count=redirect_count,
    )


def _redirect_target_from_values(
    *,
    base_url: str,
    headers: Mapping[str, str],
    allowed_domains: list[str],
    redirect_count: int,
) -> str:
    if redirect_count == _MAX_REDIRECTS:
        raise FetchError("limite de redirecionamentos excedido")
    location = _header_value(headers, "location")
    if not location:
        raise FetchError("redirecionamento sem Location")
    candidate = normalize_url(location, base_url=base_url)
    return require_allowed_url(candidate, allowed_domains)


async def _route_browser_request(
    route: Route,
    *,
    allowed_domains: list[str],
    timeout_seconds: float,
) -> str | None:
    try:
        current_url = require_allowed_url(route.request.url, allowed_domains)
    except UrlPolicyError:
        await route.abort("blockedbyclient")
        return None

    for redirect_count in range(_MAX_REDIRECTS + 1):
        if redirect_count == 0:
            route_response = await route.fetch(
                max_redirects=0,
                timeout=timeout_seconds * 1000,
            )
        else:
            route_response = await route.fetch(
                url=current_url,
                max_redirects=0,
                timeout=timeout_seconds * 1000,
            )
        try:
            response_url = require_allowed_url(
                str(getattr(route_response, "url", current_url)),
                allowed_domains,
            )
            if route_response.status not in _REDIRECT_STATUS:
                await route.fulfill(response=route_response)
                return response_url

            current_url = _redirect_target_from_values(
                base_url=response_url,
                headers=getattr(route_response, "headers", {}),
                allowed_domains=allowed_domains,
                redirect_count=redirect_count,
            )
        except (FetchError, UrlPolicyError):
            await route_response.dispose()
            await route.abort("blockedbyclient")
            return None
        await route_response.dispose()

    await route.abort("blockedbyclient")
    return None


async def _with_retries[T: _StatusResult](
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int,
    sleep: Callable[[float], Awaitable[None]],
    before_attempt: AttemptHook | None = None,
) -> T:
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        if before_attempt is not None:
            await before_attempt()
        try:
            result = await operation()
        except Exception as error:
            if not _is_transient_exception(error):
                raise
            last_error = error
        else:
            if not _is_retryable_status(result.status_code) or attempt == max_attempts:
                return result

        if attempt < max_attempts:
            await sleep(float(2 ** (attempt - 1)))

    error_name = type(last_error).__name__ if last_error is not None else "retryable_status"
    raise FetchError(f"fetch falhou após {max_attempts} tentativas ({error_name})") from last_error


def _is_retryable_status(status: int) -> bool:
    return status in _RETRYABLE_STATUS or 500 <= status <= 599


def _is_transient_exception(error: Exception) -> bool:
    if isinstance(error, OSError):
        return True
    return type(error).__module__.startswith(("curl_cffi", "httpx", "patchright"))


def _headers_indicate_pdf(headers: Mapping[str, str]) -> bool:
    content_type = _header_value(headers, "content-type").split(";", 1)[0].strip().lower()
    content_disposition = _header_value(headers, "content-disposition")
    return content_type == "application/pdf" or bool(
        _CONTENT_DISPOSITION_PDF.search(content_disposition)
    )


def _header_value(headers: Mapping[str, str], name: str) -> str:
    folded_name = name.casefold()
    return next(
        (str(value) for key, value in headers.items() if str(key).casefold() == folded_name),
        "",
    )


def _scrapling_response(page: Any) -> PageResponse:
    raw_body = getattr(page, "body", b"")
    raw_encoding = getattr(page, "encoding", None)
    encoding = raw_encoding if isinstance(raw_encoding, str) and raw_encoding else "utf-8"
    body = (
        raw_body.decode(encoding, errors="replace")
        if isinstance(raw_body, bytes)
        else str(raw_body)
    )
    raw_headers = getattr(page, "headers", {})
    headers = (
        {str(key): str(value) for key, value in raw_headers.items()}
        if hasattr(raw_headers, "items")
        else {}
    )
    return PageResponse(
        body=body,
        final_url=str(getattr(page, "url", "")),
        status_code=int(getattr(page, "status", 0)),
        headers=headers,
    )
