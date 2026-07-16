from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, cast

import pytest

from fauna_rag_scraper.discovery.clients import (
    FetchError,
    ScraplingStaticFetcher,
    _headers_indicate_pdf,
    _route_browser_request,
    _with_retries,
)
from fauna_rag_scraper.discovery.urls import UrlPolicyError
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


class FakeStaticPage:
    def __init__(
        self,
        *,
        url: str,
        status: int,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
    ) -> None:
        self.url = url
        self.status = status
        self.headers = headers or {}
        self.body = body
        self.encoding = "utf-8"


def test_static_fetcher_follows_allowed_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    from scrapling.fetchers import AsyncFetcher

    start_url = "https://www.gov.br/icmbio/inicio"
    final_url = "https://www.gov.br/icmbio/final"
    pages = {
        start_url: FakeStaticPage(
            url=start_url,
            status=302,
            headers={"Location": "/icmbio/final"},
        ),
        final_url: FakeStaticPage(url=final_url, status=200, body=b"ok"),
    }
    calls: list[str] = []

    async def fake_get(url: str, **_: object) -> FakeStaticPage:
        calls.append(url)
        return pages[url]

    monkeypatch.setattr(AsyncFetcher, "get", fake_get)
    result = asyncio.run(
        ScraplingStaticFetcher().fetch(
            start_url,
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
            max_attempts=1,
        )
    )

    assert calls == [start_url, final_url]
    assert result.final_url == final_url
    assert result.body == "ok"


def test_static_fetcher_blocks_external_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    from scrapling.fetchers import AsyncFetcher

    start_url = "https://www.gov.br/icmbio/inicio"

    async def fake_get(url: str, **_: object) -> FakeStaticPage:
        return FakeStaticPage(
            url=url,
            status=302,
            headers={"location": "https://evil.example/final"},
        )

    monkeypatch.setattr(AsyncFetcher, "get", fake_get)
    with pytest.raises(UrlPolicyError):
        asyncio.run(
            ScraplingStaticFetcher().fetch(
                start_url,
                allowed_domains=["www.gov.br"],
                timeout_seconds=5,
                max_attempts=1,
            )
        )


def test_static_fetcher_enforces_redirect_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from scrapling.fetchers import AsyncFetcher

    calls: list[str] = []

    async def fake_get(url: str, **_: object) -> FakeStaticPage:
        calls.append(url)
        index = int(url.rsplit("/", 1)[-1])
        return FakeStaticPage(
            url=url,
            status=302,
            headers={"location": f"/{index + 1}"},
        )

    monkeypatch.setattr(AsyncFetcher, "get", fake_get)
    with pytest.raises(FetchError, match="limite de redirecionamentos"):
        asyncio.run(
            ScraplingStaticFetcher().fetch(
                "https://www.gov.br/0",
                allowed_domains=["www.gov.br"],
                timeout_seconds=5,
                max_attempts=1,
            )
        )

    assert calls == [f"https://www.gov.br/{index}" for index in range(6)]


class FakeBrowserResponse:
    def __init__(
        self,
        status: int,
        *,
        url: str = "https://www.gov.br/icmbio/app.js",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self.url = url
        self.headers = headers or {}
        self.disposed = False

    async def dispose(self) -> None:
        self.disposed = True


class FakeBrowserRequest:
    def __init__(self, url: str) -> None:
        self.url = url


class FakeBrowserRoute:
    def __init__(
        self,
        url: str,
        status: int = 200,
        *,
        responses: list[FakeBrowserResponse] | None = None,
    ) -> None:
        self.request = FakeBrowserRequest(url)
        self.responses = responses or [FakeBrowserResponse(status, url=url)]
        self.response = self.responses[0]
        self.fetch_calls: list[dict[str, object]] = []
        self.abort_calls: list[str] = []
        self.fulfilled: FakeBrowserResponse | None = None

    async def fetch(self, **kwargs: object) -> FakeBrowserResponse:
        response = self.responses[len(self.fetch_calls)]
        self.fetch_calls.append(kwargs)
        return response

    async def abort(self, error_code: str) -> None:
        self.abort_calls.append(error_code)

    async def fulfill(self, *, response: FakeBrowserResponse) -> None:
        self.fulfilled = response


def test_browser_route_fetches_allowed_url_without_redirects() -> None:
    route = FakeBrowserRoute("https://www.gov.br/icmbio/app.js")

    final_url = asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert final_url == "https://www.gov.br/icmbio/app.js"
    assert route.fetch_calls == [{"max_redirects": 0, "timeout": 5000}]
    assert route.abort_calls == []
    assert route.fulfilled is route.response


def test_browser_route_follows_allowed_redirect() -> None:
    start_url = "https://www.gov.br/icmbio/redirect"
    final_url = "https://www.gov.br/icmbio/final.js"
    first = FakeBrowserResponse(
        302,
        url=start_url,
        headers={"Location": "/icmbio/final.js"},
    )
    final = FakeBrowserResponse(200, url=final_url)
    route = FakeBrowserRoute(start_url, responses=[first, final])

    result = asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert result == final_url
    assert route.fetch_calls == [
        {"max_redirects": 0, "timeout": 5000},
        {"max_redirects": 0, "timeout": 5000, "url": final_url},
    ]
    assert first.disposed is True
    assert final.disposed is False
    assert route.fulfilled is final
    assert route.abort_calls == []


def test_browser_route_blocks_external_url_before_fetch() -> None:
    route = FakeBrowserRoute("https://evil.example/app.js")

    result = asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert result is None
    assert route.fetch_calls == []
    assert route.abort_calls == ["blockedbyclient"]
    assert route.fulfilled is None


def test_browser_route_blocks_external_redirect() -> None:
    start_url = "https://www.gov.br/icmbio/redirect"
    response = FakeBrowserResponse(
        302,
        url=start_url,
        headers={"location": "https://evil.example/final"},
    )
    route = FakeBrowserRoute(start_url, responses=[response])

    result = asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert result is None
    assert response.disposed is True
    assert route.abort_calls == ["blockedbyclient"]
    assert route.fulfilled is None


def test_browser_route_blocks_redirect_response_without_location() -> None:
    route = FakeBrowserRoute(
        "https://www.gov.br/icmbio/redirect",
        status=302,
    )

    result = asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert result is None
    assert route.response.disposed is True
    assert route.abort_calls == ["blockedbyclient"]
    assert route.fulfilled is None


def test_browser_route_enforces_redirect_limit() -> None:
    responses = [
        FakeBrowserResponse(
            302,
            url=f"https://www.gov.br/{index}",
            headers={"location": f"/{index + 1}"},
        )
        for index in range(6)
    ]
    route = FakeBrowserRoute("https://www.gov.br/0", responses=responses)

    result = asyncio.run(
        _route_browser_request(
            cast(Any, route),
            allowed_domains=["www.gov.br"],
            timeout_seconds=5,
        )
    )

    assert result is None
    assert len(route.fetch_calls) == 6
    assert all(response.disposed for response in responses)
    assert route.abort_calls == ["blockedbyclient"]
    assert route.fulfilled is None
