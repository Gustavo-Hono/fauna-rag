"""Cache local validado das entradas usadas para construir o índice."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from fauna_rag_scraper.embeddings.models import EmbeddingManifest
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage


class IndexInputCacheError(RuntimeError):
    """Um JSONL local ou remoto diverge do manifesto de embeddings."""


@dataclass(frozen=True, slots=True)
class FileInfo:
    sha256: str
    content_length: int


@dataclass(frozen=True, slots=True)
class IndexInputPaths:
    chunks: Path
    embeddings: Path
    cache_hits: int


def inspect_file(path: Path) -> FileInfo:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
                size += len(block)
    except OSError as error:
        raise IndexInputCacheError(f"não foi possível ler {path.name}") from error
    if size <= 0:
        raise IndexInputCacheError(f"{path.name} está vazio")
    return FileInfo(digest.hexdigest(), size)


def validate_file(path: Path, *, sha256: str, content_length: int) -> FileInfo:
    info = inspect_file(path)
    if info.sha256 != sha256 or info.content_length != content_length:
        raise IndexInputCacheError(f"hash ou tamanho de {path.name} diverge do manifesto")
    return info


class IndexInputCache:
    """Materializa chunks e embeddings por temporários validados."""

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

    def input_directory(self, manifest: EmbeddingManifest) -> Path:
        return (
            self._root
            / "inputs"
            / manifest.document_id
            / manifest.document_sha256
            / manifest.extraction_version
            / manifest.chunking_version
            / manifest.embedding_version
            / manifest.embedding_model
        )

    async def materialize(
        self,
        manifest: EmbeddingManifest,
        *,
        chunks_key: str,
        embeddings_key: str,
    ) -> IndexInputPaths:
        directory = self.input_directory(manifest)
        chunks, chunks_hit = await self._materialize_one(
            destination=directory / "source-chunks.jsonl",
            key=chunks_key,
            provider=manifest.chunks_storage_provider,
            uri=manifest.chunks_storage_uri,
            sha256=manifest.chunks_sha256,
            content_length=manifest.chunks_content_length,
            document_id=manifest.document_id,
            kind="chunks",
        )
        embeddings, embeddings_hit = await self._materialize_one(
            destination=directory / "source-embeddings.jsonl",
            key=embeddings_key,
            provider=manifest.embeddings_storage_provider,
            uri=manifest.embeddings_storage_uri,
            sha256=manifest.embeddings_sha256,
            content_length=manifest.embeddings_content_length,
            document_id=manifest.document_id,
            kind="embeddings",
        )
        return IndexInputPaths(chunks, embeddings, int(chunks_hit) + int(embeddings_hit))

    async def _materialize_one(
        self,
        *,
        destination: Path,
        key: str,
        provider: str,
        uri: str,
        sha256: str,
        content_length: int,
        document_id: str,
        kind: str,
    ) -> tuple[Path, bool]:
        if destination.exists():
            try:
                validate_file(destination, sha256=sha256, content_length=content_length)
            except IndexInputCacheError:
                destination.unlink(missing_ok=True)
            else:
                log_event(
                    self._logger,
                    logging.INFO,
                    "index_input_cache_hit",
                    document_id=document_id,
                    artifact_kind=kind,
                    content_length=content_length,
                )
                return destination, True

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.name}.part.{uuid.uuid4().hex}")
        try:
            stored = await self._storage.download_artifact(key, temporary)
            if (
                stored.provider != provider
                or stored.uri != uri
                or stored.size != content_length
                or stored.sha256 != sha256
            ):
                raise IndexInputCacheError(f"{kind} remoto diverge do manifesto")
            validate_file(temporary, sha256=sha256, content_length=content_length)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        log_event(
            self._logger,
            logging.INFO,
            "index_input_storage_downloaded",
            document_id=document_id,
            artifact_kind=kind,
            content_length=content_length,
        )
        return destination, False
