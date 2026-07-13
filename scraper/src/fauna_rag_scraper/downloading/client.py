"""Cliente HTTP streaming para PDFs grandes."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

import google_crc32c
import httpx

from fauna_rag_scraper.discovery.urls import normalize_url, require_allowed_url
from fauna_rag_scraper.downloading.models import DownloadManifest, DownloadResponse

_RETRYABLE_STATUS = {408, 425, 429}
_REDIRECT_STATUS = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 5


class DownloadError(RuntimeError):
    """Falha de transporte ou HTTP no download."""


class PdfValidationError(DownloadError):
    """Resposta recebida não é um PDF válido segundo a política do produto."""


class PdfDownloadClient(Protocol):
    async def download(
        self,
        *,
        url: str,
        allowed_domains: list[str],
        previous_manifest: DownloadManifest | None,
        before_request: Callable[[str], Awaitable[None]] | None = None,
    ) -> DownloadResponse:
        """Downloads a PDF or confirms that the previous version is current."""
        ...


class PdfDownloader:
    """Baixa, valida e calcula checksums sem manter o arquivo em memória."""

    def __init__(
        self,
        *,
        temporary_directory: Path,
        max_size_bytes: int,
        chunk_size_bytes: int,
        timeout_seconds: float,
        max_attempts: int,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._temporary_directory = temporary_directory
        self._max_size_bytes = max_size_bytes
        self._chunk_size_bytes = chunk_size_bytes
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._transport = transport
        self._sleep = sleep

    async def download(
        self,
        *,
        url: str,
        allowed_domains: list[str],
        previous_manifest: DownloadManifest | None,
        before_request: Callable[[str], Awaitable[None]] | None = None,
    ) -> DownloadResponse:
        last_transport_error: Exception | None = None

        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await self._attempt(
                    url=url,
                    allowed_domains=allowed_domains,
                    previous_manifest=previous_manifest,
                    before_request=before_request,
                )
            except httpx.TransportError as error:
                last_transport_error = error
            else:
                if not _is_retryable_status(response.status_code):
                    return response
                if attempt == self._max_attempts:
                    raise DownloadError(
                        f"status HTTP {response.status_code} após {self._max_attempts} tentativas"
                    )

            if attempt < self._max_attempts:
                await self._sleep(float(2 ** (attempt - 1)))

        error_name = (
            type(last_transport_error).__name__
            if last_transport_error is not None
            else "transport_error"
        )
        raise DownloadError(
            f"download falhou após {self._max_attempts} tentativas ({error_name})"
        ) from last_transport_error

    async def _attempt(
        self,
        *,
        url: str,
        allowed_domains: list[str],
        previous_manifest: DownloadManifest | None,
        before_request: Callable[[str], Awaitable[None]] | None,
    ) -> DownloadResponse:
        current_url = require_allowed_url(url, allowed_domains)
        headers = {
            "Accept-Encoding": "identity",
            "User-Agent": "FaunaRAGBrasil/0.1 (pdf-ingestion)",
        }
        conditional_url: str | None = None
        if previous_manifest is not None and (
            previous_manifest.etag or previous_manifest.last_modified
        ):
            conditional_url = require_allowed_url(
                previous_manifest.resolved_pdf_url,
                allowed_domains,
            )

        timeout = httpx.Timeout(self._timeout_seconds)
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            transport=self._transport,
        ) as client:
            for redirect_count in range(_MAX_REDIRECTS + 1):
                if before_request is not None:
                    await before_request(current_url)
                request_headers = dict(headers)
                conditional_sent = current_url == conditional_url
                if conditional_sent and previous_manifest is not None:
                    if previous_manifest.etag:
                        request_headers["If-None-Match"] = previous_manifest.etag
                    if previous_manifest.last_modified:
                        request_headers["If-Modified-Since"] = previous_manifest.last_modified
                async with client.stream(
                    "GET",
                    current_url,
                    headers=request_headers,
                ) as response:
                    response_url = require_allowed_url(str(response.url), allowed_domains)
                    if response.status_code in _REDIRECT_STATUS:
                        if redirect_count == _MAX_REDIRECTS:
                            raise DownloadError("limite de redirecionamentos excedido")
                        location = response.headers.get("location")
                        if not location:
                            raise DownloadError("redirecionamento sem Location")
                        candidate = normalize_url(location, base_url=response_url)
                        current_url = require_allowed_url(candidate, allowed_domains)
                        continue

                    return await self._handle_response(
                        response=response,
                        final_url=response_url,
                        previous_manifest=previous_manifest,
                        conditional_sent=conditional_sent,
                    )

        raise DownloadError("fluxo de redirecionamento inválido")

    async def _handle_response(
        self,
        *,
        response: httpx.Response,
        final_url: str,
        previous_manifest: DownloadManifest | None,
        conditional_sent: bool,
    ) -> DownloadResponse:
        status_code = response.status_code
        if status_code == 304:
            if previous_manifest is None or not conditional_sent:
                raise DownloadError("origem retornou 304 sem validador enviado")
            return DownloadResponse(
                status="not_modified",
                status_code=status_code,
                final_url=final_url,
                etag=response.headers.get("etag") or previous_manifest.etag,
                last_modified=(
                    response.headers.get("last-modified") or previous_manifest.last_modified
                ),
            )

        if _is_retryable_status(status_code):
            return DownloadResponse(
                status="downloaded",
                status_code=status_code,
                final_url=final_url,
            )
        if status_code != 200:
            raise DownloadError(f"status HTTP não suportado: {status_code}")

        _validate_content_type(response.headers.get("content-type"))
        expected_length = _content_length(response.headers.get("content-length"))
        if expected_length is not None and expected_length > self._max_size_bytes:
            raise PdfValidationError("Content-Length excede o limite configurado")

        return await self._stream_to_temporary_file(
            response=response,
            final_url=final_url,
            expected_length=expected_length,
        )

    async def _stream_to_temporary_file(
        self,
        *,
        response: httpx.Response,
        final_url: str,
        expected_length: int | None,
    ) -> DownloadResponse:
        self._temporary_directory.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        sha256 = hashlib.sha256()
        crc32c = google_crc32c.Checksum()
        signature = bytearray()
        content_length = 0

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".fauna-rag-",
                suffix=".pdf.part",
                dir=self._temporary_directory,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                async for chunk in response.aiter_raw(chunk_size=self._chunk_size_bytes):
                    if not chunk:
                        continue
                    content_length += len(chunk)
                    if content_length > self._max_size_bytes:
                        raise PdfValidationError("PDF excede o limite configurado")

                    if len(signature) < 5:
                        signature.extend(chunk[: 5 - len(signature)])
                        if len(signature) == 5 and bytes(signature) != b"%PDF-":
                            raise PdfValidationError("assinatura real do PDF é inválida")

                    sha256.update(chunk)
                    crc32c.update(chunk)
                    temporary.write(chunk)

                temporary.flush()
                os.fsync(temporary.fileno())

            if bytes(signature) != b"%PDF-":
                raise PdfValidationError("arquivo menor que a assinatura mínima de PDF")
            if content_length == 0:
                raise PdfValidationError("PDF vazio")
            if expected_length is not None and content_length != expected_length:
                raise PdfValidationError("Content-Length diverge do corpo recebido")

            return DownloadResponse(
                status="downloaded",
                status_code=response.status_code,
                final_url=final_url,
                temporary_path=temporary_path,
                sha256=sha256.hexdigest(),
                crc32c=base64.b64encode(crc32c.digest()).decode("ascii"),
                content_length=content_length,
                etag=response.headers.get("etag"),
                last_modified=response.headers.get("last-modified"),
            )
        except BaseException:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise


def _validate_content_type(value: str | None) -> None:
    content_type = (value or "").split(";", 1)[0].strip().lower()
    if content_type != "application/pdf":
        raise PdfValidationError(f"Content-Type inválido: {content_type or 'ausente'}")


def _content_length(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except ValueError as error:
        raise PdfValidationError("Content-Length inválido") from error
    if parsed < 0:
        raise PdfValidationError("Content-Length negativo")
    return parsed


def _is_retryable_status(status: int) -> bool:
    return status in _RETRYABLE_STATUS or 500 <= status <= 599
