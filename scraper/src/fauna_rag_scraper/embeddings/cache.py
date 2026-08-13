"""Cache validado do chunks.jsonl usado como entrada dos embeddings."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from fauna_rag_scraper.chunking.models import ChunkingManifest
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage


class ChunksCacheError(RuntimeError):
    """O chunks.jsonl local ou remoto diverge do manifesto de chunking."""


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
        raise ChunksCacheError("não foi possível ler chunks.jsonl") from error
    if size <= 0:
        raise ChunksCacheError("chunks.jsonl está vazio")
    return FileInfo(digest.hexdigest(), size)


def validate_chunks(path: Path, manifest: ChunkingManifest) -> FileInfo:
    info = inspect_file(path)
    if info.sha256 != manifest.chunks_sha256:
        raise ChunksCacheError("SHA-256 de chunks.jsonl diverge do manifesto")
    if info.content_length != manifest.chunks_content_length:
        raise ChunksCacheError("tamanho de chunks.jsonl diverge do manifesto")
    return info


class EmbeddingInputCache:
    """Baixa por temporário e promove somente chunks integralmente validados."""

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

    def chunks_path(self, manifest: ChunkingManifest) -> Path:
        return (
            self._root
            / manifest.document_id
            / manifest.document_sha256
            / manifest.extraction_version
            / manifest.chunking_version
            / "source-chunks.jsonl"
        )

    async def materialize(
        self,
        manifest: ChunkingManifest,
        *,
        key: str,
    ) -> tuple[Path, bool]:
        destination = self.chunks_path(manifest)
        if destination.exists():
            try:
                validate_chunks(destination, manifest)
            except ChunksCacheError:
                destination.unlink(missing_ok=True)
            else:
                log_event(
                    self._logger,
                    logging.INFO,
                    "embedding_chunks_cache_hit",
                    document_id=manifest.document_id,
                    document_sha256=manifest.document_sha256,
                    chunks_content_length=manifest.chunks_content_length,
                )
                return destination, True

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"source-chunks.jsonl.part.{uuid.uuid4().hex}")
        try:
            stored = await self._storage.download_artifact(key, temporary)
            if (
                stored.provider != manifest.chunks_storage_provider
                or stored.uri != manifest.chunks_storage_uri
                or stored.size != manifest.chunks_content_length
                or stored.sha256 != manifest.chunks_sha256
            ):
                raise ChunksCacheError("chunks.jsonl remoto diverge do manifesto")
            validate_chunks(temporary, manifest)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        log_event(
            self._logger,
            logging.INFO,
            "embedding_chunks_storage_downloaded",
            document_id=manifest.document_id,
            document_sha256=manifest.document_sha256,
            chunks_content_length=manifest.chunks_content_length,
        )
        return destination, False
