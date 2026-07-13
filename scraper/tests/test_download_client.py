from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from fauna_rag_scraper.discovery.urls import UrlPolicyError
from fauna_rag_scraper.downloading.client import (
    DownloadError,
    PdfDownloader,
    PdfValidationError,
)
from fauna_rag_scraper.downloading.models import DownloadManifest

PDF_BYTES = b"%PDF-1.7\nsmall fixture\n%%EOF"


def _downloader(
    tmp_path: Path,
    transport: httpx.AsyncBaseTransport,
    *,
    max_size: int = 1024,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> PdfDownloader:
    return PdfDownloader(
        temporary_directory=tmp_path,
        max_size_bytes=max_size,
        chunk_size_bytes=3,
        timeout_seconds=5,
        max_attempts=3,
        transport=transport,
        sleep=sleep,
    )


def _previous_manifest() -> DownloadManifest:
    return DownloadManifest(
        schema_version=2,
        document_id="fonte-0123456789abcdef",
        source_id="fonte",
        title="Documento",
        publisher="ICMBio",
        source_page_url="https://www.gov.br/icmbio/pagina",
        pdf_url="https://www.gov.br/icmbio/documento.pdf",
        resolved_pdf_url="https://www.gov.br/icmbio/documento.pdf",
        category="teste",
        volume=None,
        storage_provider="gcs",
        storage_uri=(f"gs://bucket/raw/pdfs/fonte-0123456789abcdef/{'a' * 64}.pdf"),
        storage_version_token="1",
        storage_etag="gcs-etag",
        storage_crc32c="AAAAAA==",
        sha256="a" * 64,
        content_length=10,
        etag='"source-etag"',
        last_modified="Mon, 01 Jan 2024 00:00:00 GMT",
        discovered_at=datetime(2026, 7, 11, tzinfo=UTC),
        downloaded_at=datetime(2026, 7, 11, tzinfo=UTC),
    )


def test_downloads_in_chunks_and_calculates_sha256(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf", "ETag": '"v1"'},
            stream=httpx.ByteStream(PDF_BYTES),
        )

    result = asyncio.run(
        _downloader(tmp_path, httpx.MockTransport(handler)).download(
            url="https://www.gov.br/icmbio/documento.pdf",
            allowed_domains=["www.gov.br"],
            previous_manifest=None,
        )
    )

    assert result.sha256 == hashlib.sha256(PDF_BYTES).hexdigest()
    assert result.content_length == len(PDF_BYTES)
    assert result.crc32c is not None
    assert result.temporary_path is not None
    assert result.temporary_path.read_bytes() == PDF_BYTES
    result.temporary_path.unlink()


def test_conditional_request_reuses_previous_manifest(tmp_path: Path) -> None:
    previous = _previous_manifest()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["if-none-match"] == previous.etag
        assert request.headers["if-modified-since"] == previous.last_modified
        return httpx.Response(
            304,
            headers={
                "ETag": '"source-etag-v2"',
                "Last-Modified": "Tue, 02 Jan 2024 00:00:00 GMT",
            },
        )

    result = asyncio.run(
        _downloader(tmp_path, httpx.MockTransport(handler)).download(
            url=previous.pdf_url,
            allowed_domains=["www.gov.br"],
            previous_manifest=previous,
        )
    )

    assert result.status == "not_modified"
    assert result.temporary_path is None
    assert result.etag == '"source-etag-v2"'
    assert result.last_modified == "Tue, 02 Jan 2024 00:00:00 GMT"


def test_sends_validators_only_to_previous_resolved_url(tmp_path: Path) -> None:
    previous = _previous_manifest().model_copy(
        update={
            "pdf_url": "https://www.gov.br/icmbio/inicio.pdf",
            "resolved_pdf_url": "https://www.gov.br/icmbio/final.pdf",
        }
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path.endswith("inicio.pdf"):
            assert "if-none-match" not in request.headers
            assert "if-modified-since" not in request.headers
            return httpx.Response(302, headers={"Location": "/icmbio/final.pdf"})
        assert request.headers["if-none-match"] == previous.etag
        assert request.headers["if-modified-since"] == previous.last_modified
        return httpx.Response(304)

    result = asyncio.run(
        _downloader(tmp_path, httpx.MockTransport(handler)).download(
            url=previous.pdf_url,
            allowed_domains=["www.gov.br"],
            previous_manifest=previous,
        )
    )

    assert result.status == "not_modified"
    assert calls == [
        "https://www.gov.br/icmbio/inicio.pdf",
        "https://www.gov.br/icmbio/final.pdf",
    ]


def test_rejects_304_when_no_validator_was_sent(tmp_path: Path) -> None:
    previous = _previous_manifest().model_copy(update={"etag": None, "last_modified": None})
    transport = httpx.MockTransport(lambda _request: httpx.Response(304))

    with pytest.raises(DownloadError, match="validador"):
        asyncio.run(
            _downloader(tmp_path, transport).download(
                url=previous.pdf_url,
                allowed_domains=["www.gov.br"],
                previous_manifest=previous,
            )
        )


def test_follows_only_allowed_redirects_and_rate_limits_each_hop(tmp_path: Path) -> None:
    calls: list[str] = []
    starts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path.endswith("inicio.pdf"):
            return httpx.Response(302, headers={"Location": "/icmbio/final.pdf"})
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            stream=httpx.ByteStream(PDF_BYTES),
        )

    async def before_request(url: str) -> None:
        starts.append(url)

    result = asyncio.run(
        _downloader(tmp_path, httpx.MockTransport(handler)).download(
            url="https://www.gov.br/icmbio/inicio.pdf",
            allowed_domains=["www.gov.br"],
            previous_manifest=None,
            before_request=before_request,
        )
    )

    assert len(calls) == 2
    assert starts == calls
    assert result.final_url == "https://www.gov.br/icmbio/final.pdf"
    assert result.temporary_path is not None
    result.temporary_path.unlink()


def test_rejects_external_redirect_before_requesting_target(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://evil.example/file.pdf"})

    with pytest.raises(UrlPolicyError):
        asyncio.run(
            _downloader(tmp_path, httpx.MockTransport(handler)).download(
                url="https://www.gov.br/icmbio/inicio.pdf",
                allowed_domains=["www.gov.br"],
                previous_manifest=None,
            )
        )

    assert calls == ["https://www.gov.br/icmbio/inicio.pdf"]


@pytest.mark.parametrize(
    ("headers", "body"),
    [
        ({"Content-Type": "text/html"}, PDF_BYTES),
        ({"Content-Type": "application/pdf"}, b"<html>not a pdf</html>"),
    ],
)
def test_rejects_invalid_pdf_and_removes_temporary_file(
    tmp_path: Path,
    headers: dict[str, str],
    body: bytes,
) -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(200, headers=headers, stream=httpx.ByteStream(body))
    )

    with pytest.raises(PdfValidationError):
        asyncio.run(
            _downloader(tmp_path, transport).download(
                url="https://www.gov.br/icmbio/documento.pdf",
                allowed_domains=["www.gov.br"],
                previous_manifest=None,
            )
        )

    assert list(tmp_path.glob("*.part")) == []


def test_retries_transient_status_with_backoff(tmp_path: Path) -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            stream=httpx.ByteStream(PDF_BYTES),
        )

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    result = asyncio.run(
        _downloader(
            tmp_path,
            httpx.MockTransport(handler),
            sleep=sleep,
        ).download(
            url="https://www.gov.br/icmbio/documento.pdf",
            allowed_domains=["www.gov.br"],
            previous_manifest=None,
        )
    )

    assert calls == 2
    assert sleeps == [1.0]
    assert result.temporary_path is not None
    result.temporary_path.unlink()


@pytest.mark.parametrize("content_length", ["invalid", "-1", "1025"])
def test_rejects_invalid_or_excessive_content_length(
    tmp_path: Path,
    content_length: str,
) -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            200,
            headers={
                "Content-Type": "application/pdf",
                "Content-Length": content_length,
            },
            stream=httpx.ByteStream(PDF_BYTES),
        )
    )

    with pytest.raises(PdfValidationError):
        asyncio.run(
            _downloader(tmp_path, transport).download(
                url="https://www.gov.br/icmbio/documento.pdf",
                allowed_domains=["www.gov.br"],
                previous_manifest=None,
            )
        )

    assert list(tmp_path.glob("*.part")) == []


def test_enforces_streamed_size_without_content_length(tmp_path: Path) -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            stream=httpx.ByteStream(PDF_BYTES),
        )
    )

    with pytest.raises(PdfValidationError, match="limite"):
        asyncio.run(
            _downloader(tmp_path, transport, max_size=10).download(
                url="https://www.gov.br/icmbio/documento.pdf",
                allowed_domains=["www.gov.br"],
                previous_manifest=None,
            )
        )

    assert list(tmp_path.glob("*.part")) == []


def test_rejects_content_length_mismatch(tmp_path: Path) -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            200,
            headers={
                "Content-Type": "application/pdf",
                "Content-Length": str(len(PDF_BYTES) + 1),
            },
            stream=httpx.ByteStream(PDF_BYTES),
        )
    )

    with pytest.raises(PdfValidationError, match="diverge"):
        asyncio.run(
            _downloader(tmp_path, transport).download(
                url="https://www.gov.br/icmbio/documento.pdf",
                allowed_domains=["www.gov.br"],
                previous_manifest=None,
            )
        )


def test_rejects_redirect_to_non_default_port_before_request(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            302,
            headers={"Location": "https://www.gov.br:8443/file.pdf"},
        )

    with pytest.raises(UrlPolicyError):
        asyncio.run(
            _downloader(tmp_path, httpx.MockTransport(handler)).download(
                url="https://www.gov.br/icmbio/documento.pdf",
                allowed_domains=["www.gov.br"],
                previous_manifest=None,
            )
        )

    assert calls == 1


def test_rejects_redirect_loop_after_five_hops(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(302, headers={"Location": "/loop.pdf"})

    with pytest.raises(DownloadError, match="redirecionamentos"):
        asyncio.run(
            _downloader(tmp_path, httpx.MockTransport(handler)).download(
                url="https://www.gov.br/icmbio/documento.pdf",
                allowed_domains=["www.gov.br"],
                previous_manifest=None,
            )
        )

    assert calls == 6


def test_does_not_retry_permanent_http_error(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404)

    with pytest.raises(DownloadError, match="404"):
        asyncio.run(
            _downloader(tmp_path, httpx.MockTransport(handler)).download(
                url="https://www.gov.br/icmbio/documento.pdf",
                allowed_domains=["www.gov.br"],
                previous_manifest=None,
            )
        )

    assert calls == 1
