from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, cast

import pytest

from fauna_rag_scraper.discovery.clients import (
    FetchError,
    _headers_indicate_pdf,
    _route_browser_request,
    _with_retries,
)
from fauna_rag_scraper.models import PageResponse


def test_transport_retries_use_exponential_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []
    starts = 0

    async def operation() -> PageResponse:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise OSError("transient")
        return PageResponse(body="ok", final_url="https://www.gov.br/", status_code=200)

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def before_attempt() -> None:
        nonlocal starts
        starts += 1

    result = asyncio.run(
        _with_retries(
            operation,
            max_attempts=3,
            sleep=fake_sleep,
            before_attempt=before_attempt,
        )
    )

    assert result.status_code == 200
    assert attempts == 3
    assert sleeps == [1.0, 2.0]
    assert starts == 3


def test_transport_error_after_exact_attempt_limit() -> None:
    attempts = 0

    async def operation() -> PageResponse:
        nonlocal attempts
        attempts += 1
        raise TimeoutError

    async def no_sleep(_: float) -> None:
        return None

    with pytest.raises(FetchError, match="3 tentativas"):
        asyncio.run(_with_retries(operation, max_attempts=3, sleep=no_sleep))

    assert attempts == 3


def test_non_retryable_status_returns_immediately() -> None:
    attempts = 0
    sleep: Callable[[float], Awaitable[None]]

    async def operation() -> PageResponse:
        nonlocal attempts
        attempts += 1
        return PageResponse(body="", final_url="https://www.gov.br/", status_code=404)

    async def fail_if_called(_: float) -> None:
        raise AssertionError("sleep não deveria ser chamado")

    sleep = fail_if_called
    result = asyncio.run(_with_retries(operation, max_attempts=3, sleep=sleep))

    assert result.status_code == 404
    assert attempts == 1


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"content-type": "application/pdf; charset=binary"}, True),
        ({"content-disposition": 'attachment; filename="volume.pdf"'}, True),
        ({"content-type": "text/html"}, False),
    ],
)
def test_probe_recognizes_pdf_headers(
    headers: dict[str, str],
    expected: bool,
) -> None:
    assert _headers_indicate_pdf(headers) is expected


class FakeBrowserResponse:
    def __init__(self, status: int) -> None:
        self.status = status
        self.disposed = False

    async def dispose(self) -> None:
        self.disposed = True


class FakeBrowserRequest:
    def __init__(self, url: str) -> None:
        self.url = url


class FakeBrowserRoute:
    def __init__(self, url: str, status: int = 200) -> None:
        self.request = FakeBrowserRequest(url)
        self.response = FakeBrowserResponse(status)
        self.fetch_calls: list[dict[str, object]] = []
        self.abort_calls: list[str] = []
        self.fulfilled: FakeBrowserResponse | None = None

    async def fetch(self, **kwargs: object) -> FakeBrowserResponse:
        self.fetch_calls.append(kwargs)
        return self.response

    async def abort(self, error_code: str) -> None:
        self.abort_calls.append(error_code)

    async def fulfill(self, *, response: FakeBrowserResponse) -> None:
        self.fulfilled = response


def test_browser_route_fetches_allowed_url_without_redirects() -> None:
    route = FakeBrowserRoute("https://www.gov.br/icmbio/app.js")

    asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert route.fetch_calls == [{"max_redirects": 0, "timeout": 5000}]
    assert route.abort_calls == []
    assert route.fulfilled is route.response


def test_browser_route_blocks_external_url_before_fetch() -> None:
    route = FakeBrowserRoute("https://evil.example/app.js")

    asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert route.fetch_calls == []
    assert route.abort_calls == ["blockedbyclient"]
    assert route.fulfilled is None


def test_browser_route_blocks_redirect_response() -> None:
    route = FakeBrowserRoute(
        "https://www.gov.br/icmbio/redirect",
        status=302,
    )

    asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert route.response.disposed is True
    assert route.abort_calls == ["blockedbyclient"]
    assert route.fulfilled is None
