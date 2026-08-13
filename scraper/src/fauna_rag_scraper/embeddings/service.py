"""Orquestração incremental, retomada e publicação dos embeddings."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from fauna_rag_scraper.chunking.models import ChunkingManifest, TextChunk
from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.embeddings.cache import EmbeddingInputCache
from fauna_rag_scraper.embeddings.client import (
    EmbeddingBatch,
    EmbeddingPermanentError,
    EmbeddingTransientError,
    VertexEmbeddingClient,
)
from fauna_rag_scraper.embeddings.io import (
    EmbeddingStateError,
    append_embeddings,
    inspect_embeddings,
    load_checkpoint,
    reconcile_checkpoint,
    repair_partial_last_line,
    truncate_embeddings,
    write_checkpoint,
)
from fauna_rag_scraper.embeddings.models import (
    EMBEDDING_VERSION,
    EmbeddedChunk,
    EmbeddingCheckpoint,
    EmbeddingManifest,
    EmbeddingRun,
    manifest_matches_chunking,
    same_embedding_artifact,
)
from fauna_rag_scraper.jsonl import write_json_atomic
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage, StoredArtifact

_MAX_MANIFEST_BYTES = 1024 * 1024


class EmbeddingIntegrityError(RuntimeError):
    """Entrada, progresso ou artefato remoto diverge da identidade esperada."""


class EmbeddingClient(Protocol):
    model: str
    dimensions: int
    max_batch_size: int

    async def embed(self, texts: tuple[str, ...], *, title: str) -> EmbeddingBatch: ...


@dataclass(frozen=True, slots=True)
class _ItemResult:
    manifest: EmbeddingManifest | None = None
    embedded: bool = False
    resumed: bool = False
    unchanged: bool = False
    resumed_chunks: int = 0
    error_code: str | None = None


class EmbeddingService:
    """Gera vetores por lotes e mantém progresso local por documento."""

    def __init__(
        self,
        *,
        settings: ScraperSettings,
        storage: ExtractionArtifactStorage,
        logger: logging.Logger,
        client: EmbeddingClient | None = None,
        now: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        embedding_version: str = EMBEDDING_VERSION,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._logger = logger
        self._now = now or (lambda: datetime.now(UTC))
        self._monotonic = monotonic
        self._sleep = sleep
        self._version = embedding_version
        self._client = client or VertexEmbeddingClient(
            project=settings.require_google_cloud_project(),
            location=settings.vertex_ai_location,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            timeout_seconds=settings.embedding_request_timeout_seconds,
        )
        if self._client.model != settings.embedding_model:
            raise EmbeddingIntegrityError("modelo do cliente diverge da configuração")
        if self._client.dimensions != settings.embedding_dimensions:
            raise EmbeddingIntegrityError("dimensão do cliente diverge da configuração")
        self._batch_size = min(settings.embedding_batch_size, self._client.max_batch_size)
        if self._batch_size <= 0:
            raise EmbeddingIntegrityError("cliente não aceita batches de embeddings")
        self._cache = EmbeddingInputCache(
            root=settings.embedding_cache_directory,
            storage=storage,
            logger=logger,
        )

    async def run(
        self,
        manifests: list[ChunkingManifest],
        *,
        force: bool = False,
    ) -> EmbeddingRun:
        outcomes: list[_ItemResult] = []
        for manifest in manifests:
            outcomes.append(await self._process_document(manifest, force=force))
        completed = tuple(outcome.manifest for outcome in outcomes if outcome.manifest is not None)
        return EmbeddingRun(
            manifests=completed,
            attempted_count=len(manifests),
            embedded_count=sum(outcome.embedded for outcome in outcomes),
            resumed_count=sum(outcome.resumed for outcome in outcomes),
            unchanged_count=sum(outcome.unchanged for outcome in outcomes),
            failed_count=sum(outcome.error_code is not None for outcome in outcomes),
            embedded_chunks=sum(manifest.embedded_chunks for manifest in completed),
            resumed_chunks=sum(outcome.resumed_chunks for outcome in outcomes),
            request_count=sum(manifest.request_count for manifest in completed),
            input_token_count=sum(manifest.input_token_count for manifest in completed),
            input_character_count=sum(manifest.input_character_count for manifest in completed),
        )

    async def _process_document(
        self,
        chunking: ChunkingManifest,
        *,
        force: bool,
    ) -> _ItemResult:
        started = self._monotonic()
        log_event(
            self._logger,
            logging.INFO,
            "embedding_started",
            document_id=chunking.document_id,
            document_sha256=chunking.document_sha256,
            chunking_version=chunking.chunking_version,
            embedding_version=self._version,
            embedding_model=self._client.model,
            embedding_dimensions=self._client.dimensions,
            batch_size=self._batch_size,
            force=force,
        )
        try:
            if not force:
                existing = await self._read_version_manifest(chunking)
                if existing is not None:
                    await self._validate_published_manifest(existing, chunking)
                    await self._ensure_latest(existing, chunking)
                    self._log_completed(existing, started, resumed_chunks=0, unchanged=True)
                    return _ItemResult(manifest=existing, unchanged=True)
            else:
                self._clear_local_progress(chunking)

            chunks_path, _cache_hit = await self._cache.materialize(
                chunking,
                key=self._chunks_key(chunking),
            )
            embeddings_path, checkpoint_path = self._local_paths(chunking)
            repaired = repair_partial_last_line(embeddings_path)
            progress_count = inspect_embeddings(
                embeddings_path,
                document_id=chunking.document_id,
                document_sha256=chunking.document_sha256,
                extraction_version=chunking.extraction_version,
                chunking_version=chunking.chunking_version,
                embedding_version=self._version,
                embedding_model=self._client.model,
                embedding_dimensions=self._client.dimensions,
            )
            loaded = load_checkpoint(checkpoint_path)
            if loaded is None and progress_count:
                truncate_embeddings(embeddings_path, 0)
                progress_count = 0
            elif loaded is not None and progress_count > loaded.embedded_chunks:
                truncate_embeddings(embeddings_path, loaded.embedded_chunks)
                progress_count = loaded.embedded_chunks

            checkpoint = reconcile_checkpoint(
                checkpoint=loaded,
                embedded_count=progress_count,
                document_id=chunking.document_id,
                document_sha256=chunking.document_sha256,
                extraction_version=chunking.extraction_version,
                chunking_version=chunking.chunking_version,
                chunks_sha256=chunking.chunks_sha256,
                total_chunks=chunking.chunk_count,
                embedding_version=self._version,
                embedding_model=self._client.model,
                embedding_dimensions=self._client.dimensions,
                batch_size=self._batch_size,
                now=self._now(),
            )
            write_checkpoint(checkpoint_path, checkpoint)
            resumed_chunks = checkpoint.next_chunk_index
            resumed = 0 < resumed_chunks < chunking.chunk_count
            if loaded is not None:
                log_event(
                    self._logger,
                    logging.INFO,
                    "embedding_checkpoint_loaded",
                    document_id=chunking.document_id,
                    document_sha256=chunking.document_sha256,
                    next_chunk_index=checkpoint.next_chunk_index,
                    repaired_partial_line=repaired,
                )
            if resumed:
                log_event(
                    self._logger,
                    logging.INFO,
                    "embedding_resumed",
                    document_id=chunking.document_id,
                    document_sha256=chunking.document_sha256,
                    resumed_chunks=resumed_chunks,
                    embedding_version=self._version,
                )

            seen_chunks = await self._process_chunks(
                chunking=chunking,
                chunks_path=chunks_path,
                embeddings_path=embeddings_path,
                checkpoint_path=checkpoint_path,
                checkpoint=checkpoint,
            )
            checkpoint = load_checkpoint(checkpoint_path)
            if checkpoint is None or checkpoint.status != "completed":
                raise EmbeddingStateError("checkpoint final não está completo")
            if seen_chunks != chunking.chunk_count:
                raise EmbeddingStateError("chunks.jsonl não cobre o total declarado")
            final_count = inspect_embeddings(
                embeddings_path,
                document_id=chunking.document_id,
                document_sha256=chunking.document_sha256,
                extraction_version=chunking.extraction_version,
                chunking_version=chunking.chunking_version,
                embedding_version=self._version,
                embedding_model=self._client.model,
                embedding_dimensions=self._client.dimensions,
            )
            if final_count != checkpoint.embedded_chunks or final_count <= 0:
                raise EmbeddingStateError("embeddings.jsonl final está vazio ou incompleto")
            embeddings_sha256, embeddings_size = _file_sha256(embeddings_path)
            canonical = await self._publish(
                chunking=chunking,
                checkpoint=checkpoint,
                embeddings_path=embeddings_path,
                embeddings_sha256=embeddings_sha256,
                embeddings_size=embeddings_size,
            )
            self._log_completed(
                canonical,
                started,
                resumed_chunks=resumed_chunks,
                unchanged=False,
            )
            return _ItemResult(
                manifest=canonical,
                embedded=True,
                resumed=resumed,
                resumed_chunks=resumed_chunks,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log_event(
                self._logger,
                logging.ERROR,
                "embedding_failed",
                document_id=chunking.document_id,
                document_sha256=chunking.document_sha256,
                chunking_version=chunking.chunking_version,
                embedding_version=self._version,
                embedding_model=self._client.model,
                error_code=type(error).__name__,
                error_detail=str(error),
                duration_ms=round((self._monotonic() - started) * 1000),
            )
            return _ItemResult(error_code=type(error).__name__)

    async def _process_chunks(
        self,
        *,
        chunking: ChunkingManifest,
        chunks_path: Path,
        embeddings_path: Path,
        checkpoint_path: Path,
        checkpoint: EmbeddingCheckpoint,
    ) -> int:
        seen_chunks = 0
        batch: list[TextChunk] = []
        try:
            source = chunks_path.open("r", encoding="utf-8")
        except OSError as error:
            raise EmbeddingStateError("não foi possível abrir chunks.jsonl") from error
        with source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    raise EmbeddingStateError(f"linha vazia em chunks.jsonl: {line_number}")
                try:
                    chunk = TextChunk.model_validate_json(line)
                except ValidationError as error:
                    raise EmbeddingStateError(
                        f"chunk inválido em chunks.jsonl: {line_number}"
                    ) from error
                self._validate_chunk(chunk, chunking, expected_index=seen_chunks)
                seen_chunks += 1
                if chunk.chunk_index < checkpoint.next_chunk_index:
                    continue
                batch.append(chunk)
                if len(batch) == self._batch_size:
                    checkpoint = await self._embed_batch(
                        batch=tuple(batch),
                        chunking=chunking,
                        embeddings_path=embeddings_path,
                        checkpoint_path=checkpoint_path,
                        checkpoint=checkpoint,
                    )
                    batch.clear()
            if batch:
                checkpoint = await self._embed_batch(
                    batch=tuple(batch),
                    chunking=chunking,
                    embeddings_path=embeddings_path,
                    checkpoint_path=checkpoint_path,
                    checkpoint=checkpoint,
                )
        return seen_chunks

    async def _embed_batch(
        self,
        *,
        batch: tuple[TextChunk, ...],
        chunking: ChunkingManifest,
        embeddings_path: Path,
        checkpoint_path: Path,
        checkpoint: EmbeddingCheckpoint,
    ) -> EmbeddingCheckpoint:
        expected_index = checkpoint.next_chunk_index
        if any(chunk.chunk_index != expected_index + offset for offset, chunk in enumerate(batch)):
            raise EmbeddingStateError("batch contém lacuna ou duplicata")
        result = await self._embed_with_retry(
            texts=tuple(chunk.text for chunk in batch),
            title=chunking.title,
            document_id=chunking.document_id,
            first_chunk_index=expected_index,
        )
        if len(result.vectors) != len(batch):
            raise EmbeddingPermanentError("quantidade de vetores diverge do batch")
        expected_characters = sum(len(chunk.text) for chunk in batch)
        if result.input_character_count != expected_characters:
            raise EmbeddingPermanentError("contagem de caracteres diverge do batch")
        embedded: list[EmbeddedChunk] = []
        for chunk, vector in zip(batch, result.vectors, strict=True):
            if vector.truncated:
                raise EmbeddingPermanentError("Vertex AI truncou um chunk")
            embedded.append(
                EmbeddedChunk(
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    document_id=chunk.document_id,
                    document_sha256=chunk.document_sha256,
                    text_sha256=chunk.text_sha256,
                    embedding=vector.values,
                    embedding_dimensions=self._client.dimensions,
                    embedding_model=self._client.model,
                    token_count=vector.token_count,
                    extraction_version=chunk.extraction_version,
                    chunking_version=chunk.chunking_version,
                    embedding_version=self._version,
                )
            )
        append_embeddings(embeddings_path, embedded)
        next_index = expected_index + len(batch)
        checkpoint = checkpoint.model_copy(
            update={
                "status": ("completed" if next_index == chunking.chunk_count else "in_progress"),
                "next_chunk_index": next_index,
                "embedded_chunks": next_index,
                "request_count": checkpoint.request_count + 1,
                "input_token_count": checkpoint.input_token_count
                + sum(vector.token_count for vector in result.vectors),
                "input_character_count": checkpoint.input_character_count
                + result.input_character_count,
                "updated_at": self._now(),
            }
        )
        write_checkpoint(checkpoint_path, checkpoint)
        log_event(
            self._logger,
            logging.DEBUG,
            "embedding_checkpoint_saved",
            document_id=chunking.document_id,
            document_sha256=chunking.document_sha256,
            next_chunk_index=checkpoint.next_chunk_index,
            request_count=checkpoint.request_count,
        )
        return checkpoint

    async def _embed_with_retry(
        self,
        *,
        texts: tuple[str, ...],
        title: str,
        document_id: str,
        first_chunk_index: int,
    ) -> EmbeddingBatch:
        for attempt in range(1, self._settings.embedding_max_attempts + 1):
            try:
                return await self._client.embed(texts, title=title)
            except EmbeddingTransientError:
                if attempt >= self._settings.embedding_max_attempts:
                    raise
                delay = self._settings.embedding_retry_base_seconds * (2 ** (attempt - 1))
                log_event(
                    self._logger,
                    logging.WARNING,
                    "embedding_retry_scheduled",
                    document_id=document_id,
                    first_chunk_index=first_chunk_index,
                    batch_size=len(texts),
                    attempt=attempt,
                    delay_ms=round(delay * 1000),
                )
                await self._sleep(delay)
        raise AssertionError("loop de retry terminou sem resultado")

    @staticmethod
    def _validate_chunk(
        chunk: TextChunk,
        chunking: ChunkingManifest,
        *,
        expected_index: int,
    ) -> None:
        if (
            chunk.document_id != chunking.document_id
            or chunk.document_sha256 != chunking.document_sha256
            or chunk.extraction_version != chunking.extraction_version
            or chunk.chunking_version != chunking.chunking_version
        ):
            raise EmbeddingStateError("chunk pertence a outro documento ou versão")
        if chunk.chunk_index != expected_index:
            raise EmbeddingStateError("chunks.jsonl contém lacuna ou duplicata")
        if expected_index >= chunking.chunk_count:
            raise EmbeddingStateError("chunks.jsonl excede o total declarado")

    async def _publish(
        self,
        *,
        chunking: ChunkingManifest,
        checkpoint: EmbeddingCheckpoint,
        embeddings_path: Path,
        embeddings_sha256: str,
        embeddings_size: int,
    ) -> EmbeddingManifest:
        embeddings_key = self._embeddings_key(chunking)
        stored_embeddings = await self._storage.upload_artifact(
            key=embeddings_key,
            path=embeddings_path,
            content_type="application/x-ndjson; charset=utf-8",
            sha256=embeddings_sha256,
            overwrite=False,
        )
        _validate_stored_embeddings(
            stored_embeddings,
            embeddings_sha256,
            embeddings_size,
        )
        candidate = EmbeddingManifest(
            source_id=chunking.source_id,
            document_id=chunking.document_id,
            document_sha256=chunking.document_sha256,
            title=chunking.title,
            source_url=chunking.source_url,
            extraction_version=chunking.extraction_version,
            chunking_version=chunking.chunking_version,
            chunking_status=chunking.status,
            chunks_storage_provider=chunking.chunks_storage_provider,
            chunks_storage_uri=chunking.chunks_storage_uri,
            chunks_sha256=chunking.chunks_sha256,
            chunks_content_length=chunking.chunks_content_length,
            chunk_count=chunking.chunk_count,
            embedding_version=self._version,
            embedding_model=self._client.model,
            embedding_dimensions=self._client.dimensions,
            batch_size=self._batch_size,
            embedded_chunks=checkpoint.embedded_chunks,
            request_count=checkpoint.request_count,
            input_token_count=checkpoint.input_token_count,
            input_character_count=checkpoint.input_character_count,
            embeddings_storage_provider=stored_embeddings.provider,
            embeddings_storage_uri=stored_embeddings.uri,
            embeddings_sha256=embeddings_sha256,
            embeddings_content_length=embeddings_size,
            started_at=checkpoint.started_at,
            completed_at=self._now(),
        )

        version_key = self._version_manifest_key(chunking)
        existing = await self._read_manifest_key(version_key)
        if existing is None:
            manifest_path = embeddings_path.with_name(".embedding-manifest.json")
            write_json_atomic(manifest_path, candidate.model_dump_json())
            try:
                manifest_sha256, _size = _file_sha256(manifest_path)
                await self._storage.upload_artifact(
                    key=version_key,
                    path=manifest_path,
                    content_type="application/json; charset=utf-8",
                    sha256=manifest_sha256,
                    overwrite=False,
                )
            finally:
                manifest_path.unlink(missing_ok=True)
            canonical = await self._read_manifest_key(version_key)
            if canonical is None:
                raise EmbeddingIntegrityError("manifesto não foi encontrado após publicação")
        else:
            canonical = existing
        if not same_embedding_artifact(canonical, candidate):
            raise EmbeddingIntegrityError(
                "manifesto versionado diverge; incremente embedding_version"
            )
        await self._write_latest(canonical, chunking, embeddings_path.parent)
        log_event(
            self._logger,
            logging.INFO,
            "embedding_artifacts_published",
            document_id=chunking.document_id,
            document_sha256=chunking.document_sha256,
            embeddings_storage_uri=canonical.embeddings_storage_uri,
            embedding_version=self._version,
            embedding_model=self._client.model,
        )
        return canonical

    async def _read_version_manifest(
        self,
        chunking: ChunkingManifest,
    ) -> EmbeddingManifest | None:
        manifest = await self._read_manifest_key(self._version_manifest_key(chunking))
        if manifest is None:
            return None
        if not manifest_matches_chunking(manifest, chunking):
            raise EmbeddingIntegrityError("manifesto remoto pertence a outro chunking")
        if (
            manifest.embedding_version != self._version
            or manifest.embedding_model != self._client.model
            or manifest.embedding_dimensions != self._client.dimensions
            or manifest.batch_size != self._batch_size
        ):
            raise EmbeddingIntegrityError("configuração diverge; incremente embedding_version")
        return manifest

    async def _read_manifest_key(self, key: str) -> EmbeddingManifest | None:
        payload = await self._storage.read_artifact(key, max_size_bytes=_MAX_MANIFEST_BYTES)
        if payload is None:
            return None
        try:
            return EmbeddingManifest.model_validate_json(payload)
        except ValidationError as error:
            raise EmbeddingIntegrityError("manifesto remoto de embeddings é inválido") from error

    async def _validate_published_manifest(
        self,
        manifest: EmbeddingManifest,
        chunking: ChunkingManifest,
    ) -> None:
        if not manifest_matches_chunking(manifest, chunking):
            raise EmbeddingIntegrityError("manifesto remoto pertence a outro chunking")
        stored = await self._storage.get_artifact(self._embeddings_key(chunking))
        if stored is None:
            raise EmbeddingIntegrityError("embeddings.jsonl remoto não existe")
        if stored.uri != manifest.embeddings_storage_uri:
            raise EmbeddingIntegrityError("manifesto aponta para embeddings.jsonl inesperado")
        _validate_stored_embeddings(
            stored,
            manifest.embeddings_sha256,
            manifest.embeddings_content_length,
        )

    async def _ensure_latest(
        self,
        canonical: EmbeddingManifest,
        chunking: ChunkingManifest,
    ) -> None:
        latest = await self._read_manifest_key(self._latest_manifest_key(chunking))
        if latest == canonical:
            return
        embeddings_path, _checkpoint_path = self._local_paths(chunking)
        await self._write_latest(canonical, chunking, embeddings_path.parent)

    async def _write_latest(
        self,
        canonical: EmbeddingManifest,
        chunking: ChunkingManifest,
        temporary_directory: Path,
    ) -> None:
        latest_path = temporary_directory / ".embedding-latest.json"
        write_json_atomic(latest_path, canonical.model_dump_json())
        try:
            latest_sha256, _size = _file_sha256(latest_path)
            await self._storage.upload_artifact(
                key=self._latest_manifest_key(chunking),
                path=latest_path,
                content_type="application/json; charset=utf-8",
                sha256=latest_sha256,
                overwrite=True,
            )
        finally:
            latest_path.unlink(missing_ok=True)

    def _local_paths(self, chunking: ChunkingManifest) -> tuple[Path, Path]:
        directory = (
            self._settings.embedding_cache_directory
            / chunking.document_id
            / chunking.document_sha256
            / chunking.extraction_version
            / chunking.chunking_version
            / self._version
            / self._client.model
        )
        return directory / "embeddings.jsonl", directory / "checkpoint.json"

    def _clear_local_progress(self, chunking: ChunkingManifest) -> None:
        embeddings_path, checkpoint_path = self._local_paths(chunking)
        embeddings_path.unlink(missing_ok=True)
        checkpoint_path.unlink(missing_ok=True)
        embeddings_path.with_name(".embedding-manifest.json").unlink(missing_ok=True)
        embeddings_path.with_name(".embedding-latest.json").unlink(missing_ok=True)
        if embeddings_path.parent.exists():
            for temporary in embeddings_path.parent.glob(".*.tmp"):
                if temporary.is_file():
                    temporary.unlink(missing_ok=True)

    def _chunks_key(self, chunking: ChunkingManifest) -> str:
        prefix = self._settings.storage_processed_prefix
        return (
            f"{prefix}/chunks/{chunking.document_id}/{chunking.document_sha256}/"
            f"{chunking.extraction_version}/{chunking.chunking_version}/chunks.jsonl"
        )

    def _embeddings_key(self, chunking: ChunkingManifest) -> str:
        prefix = self._settings.storage_processed_prefix
        return (
            f"{prefix}/embeddings/{chunking.document_id}/{chunking.document_sha256}/"
            f"{chunking.extraction_version}/{chunking.chunking_version}/"
            f"{self._version}/{self._client.model}/embeddings.jsonl"
        )

    def _version_manifest_key(self, chunking: ChunkingManifest) -> str:
        prefix = self._settings.storage_embedding_manifest_prefix
        return (
            f"{prefix}/{chunking.document_id}/{chunking.document_sha256}/"
            f"{chunking.extraction_version}/{chunking.chunking_version}/"
            f"{self._version}/{self._client.model}.json"
        )

    def _latest_manifest_key(self, chunking: ChunkingManifest) -> str:
        prefix = self._settings.storage_embedding_manifest_prefix
        return f"{prefix}/{chunking.document_id}/latest.json"

    def _log_completed(
        self,
        manifest: EmbeddingManifest,
        started: float,
        *,
        resumed_chunks: int,
        unchanged: bool,
    ) -> None:
        log_event(
            self._logger,
            logging.INFO,
            "embedding_completed",
            document_id=manifest.document_id,
            document_sha256=manifest.document_sha256,
            chunk_count=manifest.chunk_count,
            embedded_chunks=manifest.embedded_chunks,
            resumed_chunks=resumed_chunks,
            request_count=manifest.request_count,
            input_token_count=manifest.input_token_count,
            input_character_count=manifest.input_character_count,
            duration_ms=round((self._monotonic() - started) * 1000),
            chunking_version=manifest.chunking_version,
            embedding_version=manifest.embedding_version,
            embedding_model=manifest.embedding_model,
            embedding_dimensions=manifest.embedding_dimensions,
            unchanged=unchanged,
        )


def _file_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    if size <= 0:
        raise EmbeddingIntegrityError("artefato local está vazio")
    return digest.hexdigest(), size


def _validate_stored_embeddings(stored: StoredArtifact, sha256: str, size: int) -> None:
    if stored.sha256 != sha256 or stored.size != size:
        raise EmbeddingIntegrityError("embeddings.jsonl remoto diverge do resultado local")
