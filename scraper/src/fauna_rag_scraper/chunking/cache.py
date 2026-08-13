"""Cache validado do pages.jsonl usado como entrada do chunking."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from fauna_rag_scraper.extraction.models import ExtractionManifest
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage


class PagesCacheError(RuntimeError):
    """O pages.jsonl local ou remoto diverge do manifesto de extração."""


@dataclass(frozen=True, slots=True)
class FileInfo:
    sha256: str
    content_length: int


def inspect_file(path: Path) -> FileInfo:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
                size += len(block)
    except OSError as error:
        raise PagesCacheError("não foi possível ler pages.jsonl") from error
    if size <= 0:
        raise PagesCacheError("pages.jsonl está vazio")
    return FileInfo(digest.hexdigest(), size)


def validate_pages(path: Path, manifest: ExtractionManifest) -> FileInfo:
    info = inspect_file(path)
    if info.sha256 != manifest.pages_sha256:
        raise PagesCacheError("SHA-256 de pages.jsonl diverge do manifesto")
    if info.content_length != manifest.pages_content_length:
        raise PagesCacheError("tamanho de pages.jsonl diverge do manifesto")
    return info


class ChunkingInputCache:
    """Baixa por temporário e promove somente o JSONL integralmente validado."""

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

    def pages_path(self, manifest: ExtractionManifest) -> Path:
        return (
            self._root
            / manifest.document_id
            / manifest.document_sha256
            / manifest.extraction_version
            / "source-pages.jsonl"
        )

    async def materialize(
        self,
        manifest: ExtractionManifest,
        *,
        key: str,
    ) -> tuple[Path, bool]:
        destination = self.pages_path(manifest)
        if destination.exists():
            try:
                validate_pages(destination, manifest)
            except PagesCacheError:
                destination.unlink(missing_ok=True)
            else:
                log_event(
                    self._logger,
                    logging.INFO,
                    "chunking_pages_cache_hit",
                    document_id=manifest.document_id,
                    document_sha256=manifest.document_sha256,
                    pages_content_length=manifest.pages_content_length,
                )
                return destination, True

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"source-pages.jsonl.part.{uuid.uuid4().hex}")
        try:
            stored = await self._storage.download_artifact(key, temporary)
            if (
                stored.provider != manifest.pages_storage_provider
                or stored.uri != manifest.pages_storage_uri
                or stored.size != manifest.pages_content_length
                or stored.sha256 != manifest.pages_sha256
            ):
                raise PagesCacheError("pages.jsonl remoto diverge do manifesto")
            validate_pages(temporary, manifest)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        log_event(
            self._logger,
            logging.INFO,
            "chunking_pages_storage_downloaded",
            document_id=manifest.document_id,
            document_sha256=manifest.document_sha256,
            pages_content_length=manifest.pages_content_length,
        )
        return destination, False
