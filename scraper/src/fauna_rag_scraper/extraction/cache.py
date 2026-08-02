"""Cache local validado dos PDFs usados pela extração."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import google_crc32c

from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage


class PdfCacheError(RuntimeError):
    """O arquivo local ou remoto não corresponde ao manifesto de download."""


@dataclass(frozen=True, slots=True)
class PdfFileInfo:
    sha256: str
    crc32c: str
    content_length: int


def inspect_pdf(path: Path) -> PdfFileInfo:
    """Calcula checksums e valida assinatura sem carregar o arquivo na memória."""

    sha256 = hashlib.sha256()
    crc32c = google_crc32c.Checksum()
    signature = bytearray()
    content_length = 0
    try:
        with path.open("rb") as pdf:
            while chunk := pdf.read(1024 * 1024):
                content_length += len(chunk)
                if len(signature) < 5:
                    signature.extend(chunk[: 5 - len(signature)])
                sha256.update(chunk)
                crc32c.update(chunk)
    except OSError as error:
        raise PdfCacheError("não foi possível ler o PDF local") from error

    if bytes(signature) != b"%PDF-":
        raise PdfCacheError("assinatura do PDF local é inválida")
    if content_length <= 0:
        raise PdfCacheError("PDF local está vazio")
    return PdfFileInfo(
        sha256=sha256.hexdigest(),
        crc32c=base64.b64encode(crc32c.digest()).decode("ascii"),
        content_length=content_length,
    )


def validate_pdf(path: Path, manifest: DownloadManifest) -> PdfFileInfo:
    info = inspect_pdf(path)
    if info.sha256 != manifest.sha256:
        raise PdfCacheError("SHA-256 do cache diverge do manifesto")
    if info.crc32c != manifest.storage_crc32c:
        raise PdfCacheError("CRC32C do cache diverge do manifesto")
    if info.content_length != manifest.content_length:
        raise PdfCacheError("tamanho do cache diverge do manifesto")
    return info


class ExtractionCache:
    """Obtém e promove somente PDFs completamente validados."""

    def __init__(
        self,
        *,
        root: Path,
        storage: ExtractionArtifactStorage,
        logger: logging.Logger,
    ) -> None:
        self._root = root
        self._storage = storage
        self._logger = logger

    def pdf_path(self, manifest: DownloadManifest) -> Path:
        return self._root / manifest.document_id / manifest.sha256 / "source.pdf"

    async def materialize(self, manifest: DownloadManifest) -> tuple[Path, bool]:
        destination = self.pdf_path(manifest)
        if destination.exists():
            try:
                validate_pdf(destination, manifest)
            except PdfCacheError:
                destination.unlink(missing_ok=True)
            else:
                log_event(
                    self._logger,
                    logging.INFO,
                    "pdf_extraction_cache_hit",
                    document_id=manifest.document_id,
                    document_sha256=manifest.sha256,
                    content_length=manifest.content_length,
                )
                return destination, True

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"source.pdf.part.{uuid.uuid4().hex}")
        try:
            stored = await self._storage.download_pdf(manifest, temporary)
            if (
                stored.provider != manifest.storage_provider
                or stored.uri != manifest.storage_uri
                or stored.size != manifest.content_length
                or stored.crc32c != manifest.storage_crc32c
                or stored.version_token != manifest.storage_version_token
                or (manifest.storage_etag is not None and stored.etag != manifest.storage_etag)
            ):
                raise PdfCacheError("objeto baixado diverge do manifesto")
            validate_pdf(temporary, manifest)
            with temporary.open("rb") as file_handle:
                os.fsync(file_handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        log_event(
            self._logger,
            logging.INFO,
            "pdf_extraction_storage_downloaded",
            document_id=manifest.document_id,
            document_sha256=manifest.sha256,
            content_length=manifest.content_length,
        )
        return destination, False
