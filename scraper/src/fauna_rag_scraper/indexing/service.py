"""Orquestração da construção, validação e publicação do índice de corpus."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.embeddings.models import EmbeddingManifest
from fauna_rag_scraper.indexing.builder import (
    BuiltFile,
    BuiltIndex,
    build_index,
    validate_faiss_index,
)
from fauna_rag_scraper.indexing.cache import (
    IndexInputCache,
    IndexInputPaths,
    inspect_file,
    validate_file,
)
from fauna_rag_scraper.indexing.models import (
    INDEX_VERSION,
    IndexArtifact,
    IndexDocument,
    KnowledgeIndexManifest,
    KnowledgeIndexRun,
    define_corpus,
    same_index_artifact,
)
from fauna_rag_scraper.jsonl import write_json_atomic
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage, StoredArtifact

_MAX_MANIFEST_BYTES = 4 * 1024 * 1024


class KnowledgeIndexIntegrityError(RuntimeError):
    """Entradas ou artefatos do índice divergem da identidade esperada."""


class KnowledgeIndexService:
    """Constrói um índice exato único para um conjunto homogêneo de documentos."""

    def __init__(
        self,
        *,
        settings: ScraperSettings,
        storage: ExtractionArtifactStorage,
        logger: logging.Logger,
        now: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        index_version: str = INDEX_VERSION,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._logger = logger
        self._now = now or (lambda: datetime.now(UTC))
        self._monotonic = monotonic
        self._index_version = index_version
        self._cache = IndexInputCache(
            root=settings.indexing_cache_directory,
            storage=storage,
            logger=logger,
        )

    async def run(
        self,
        manifests: list[EmbeddingManifest],
        *,
        force: bool = False,
    ) -> KnowledgeIndexRun:
        started = self._monotonic()
        corpus_version = "unknown"
        corpus_sha256 = "unknown"
        try:
            ordered, documents, corpus_sha256, corpus_version = define_corpus(manifests)
            first = ordered[0]
            log_event(
                self._logger,
                logging.INFO,
                "knowledge_index_started",
                corpus_version=corpus_version,
                corpus_sha256=corpus_sha256,
                index_version=self._index_version,
                document_count=len(ordered),
                chunk_count=sum(item.chunk_count for item in ordered),
                embedding_model=first.embedding_model,
                embedding_dimensions=first.embedding_dimensions,
                force=force,
            )

            if not force:
                existing = await self._read_manifest(self._manifest_key(corpus_version))
                if existing is not None:
                    self._validate_manifest_identity(
                        existing,
                        documents=documents,
                        corpus_sha256=corpus_sha256,
                        corpus_version=corpus_version,
                        source=first,
                    )
                    await self._validate_published_artifacts(existing, verify_reconstruction=True)
                    await self._ensure_latest(existing)
                    self._log_completed(existing, started, unchanged=True, cache_hits=0)
                    return KnowledgeIndexRun(existing, built=False, unchanged=True, failed=False)
            else:
                self._clear_local_build(corpus_version)

            inputs: list[tuple[EmbeddingManifest, IndexInputPaths]] = []
            cache_hits = 0
            for manifest in ordered:
                paths = await self._cache.materialize(
                    manifest,
                    chunks_key=self._chunks_key(manifest),
                    embeddings_key=self._embeddings_key(manifest),
                )
                inputs.append((manifest, paths))
                cache_hits += paths.cache_hits

            output_directory = self._build_directory(corpus_version)
            built = await asyncio.to_thread(
                build_index,
                documents=tuple(inputs),
                output_directory=output_directory,
                dimensions=first.embedding_dimensions,
                batch_size=self._settings.index_build_batch_size,
            )
            if built.chunk_count != sum(item.chunk_count for item in ordered):
                raise KnowledgeIndexIntegrityError("índice não cobre todos os chunks do corpus")
            canonical = await self._publish(
                built=built,
                documents=documents,
                corpus_sha256=corpus_sha256,
                corpus_version=corpus_version,
                source=first,
            )
            self._log_completed(canonical, started, unchanged=False, cache_hits=cache_hits)
            return KnowledgeIndexRun(canonical, built=True, unchanged=False, failed=False)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log_event(
                self._logger,
                logging.ERROR,
                "knowledge_index_failed",
                corpus_version=corpus_version,
                corpus_sha256=corpus_sha256,
                index_version=self._index_version,
                error_code=type(error).__name__,
                error_detail=str(error),
                duration_ms=round((self._monotonic() - started) * 1000),
            )
            return KnowledgeIndexRun(
                manifest=None,
                built=False,
                unchanged=False,
                failed=True,
                error_code=type(error).__name__,
            )

    async def _publish(
        self,
        *,
        built: BuiltIndex,
        documents: tuple[IndexDocument, ...],
        corpus_sha256: str,
        corpus_version: str,
        source: EmbeddingManifest,
    ) -> KnowledgeIndexManifest:
        stored_index = await self._upload_built_file(
            self._index_key(corpus_version), built.index, "application/octet-stream"
        )
        stored_chunks = await self._upload_built_file(
            self._chunks_output_key(corpus_version),
            built.chunks,
            "application/x-ndjson; charset=utf-8",
        )
        stored_map = await self._upload_built_file(
            self._vector_map_key(corpus_version),
            built.vector_map,
            "application/x-ndjson; charset=utf-8",
        )
        candidate = KnowledgeIndexManifest(
            index_version=self._index_version,
            corpus_version=corpus_version,
            corpus_sha256=corpus_sha256,
            embedding_provider=source.embedding_provider,
            embedding_model=source.embedding_model,
            embedding_dimensions=source.embedding_dimensions,
            embedding_task_type=source.embedding_task_type,
            embedding_version=source.embedding_version,
            chunking_version=source.chunking_version,
            document_count=len(documents),
            chunk_count=built.chunk_count,
            documents=documents,
            index_artifact=_artifact(stored_index, built.index),
            chunks_artifact=_artifact(stored_chunks, built.chunks),
            vector_map_artifact=_artifact(stored_map, built.vector_map),
            created_at=self._now(),
        )

        await self._validate_remote_index(candidate)
        manifest_key = self._manifest_key(corpus_version)
        existing = await self._read_manifest(manifest_key)
        if existing is None:
            manifest_path = built.index.path.parent / ".manifest.json"
            write_json_atomic(manifest_path, candidate.model_dump_json())
            try:
                info = inspect_file(manifest_path)
                stored_manifest = await self._storage.upload_artifact(
                    key=manifest_key,
                    path=manifest_path,
                    content_type="application/json; charset=utf-8",
                    sha256=info.sha256,
                    overwrite=False,
                )
                _validate_stored(stored_manifest, info.sha256, info.content_length)
            finally:
                manifest_path.unlink(missing_ok=True)
            existing = await self._read_manifest(manifest_key)
            if existing is None:
                raise KnowledgeIndexIntegrityError(
                    "manifesto do índice não foi encontrado após publicação"
                )
        if not same_index_artifact(existing, candidate):
            raise KnowledgeIndexIntegrityError(
                "manifesto versionado diverge; incremente index_version"
            )

        await self._ensure_latest(existing)
        log_event(
            self._logger,
            logging.INFO,
            "knowledge_index_artifacts_published",
            corpus_version=corpus_version,
            index_version=self._index_version,
            index_storage_uri=existing.index_artifact.storage_uri,
            chunk_count=existing.chunk_count,
        )
        return existing

    async def _upload_built_file(
        self,
        key: str,
        built: BuiltFile,
        content_type: str,
    ) -> StoredArtifact:
        stored = await self._storage.upload_artifact(
            key=key,
            path=built.path,
            content_type=content_type,
            sha256=built.sha256,
            overwrite=False,
        )
        _validate_stored(stored, built.sha256, built.content_length)
        return stored

    async def _validate_published_artifacts(
        self,
        manifest: KnowledgeIndexManifest,
        *,
        verify_reconstruction: bool,
    ) -> None:
        expected = (
            (self._index_key(manifest.corpus_version), manifest.index_artifact),
            (self._chunks_output_key(manifest.corpus_version), manifest.chunks_artifact),
            (self._vector_map_key(manifest.corpus_version), manifest.vector_map_artifact),
        )
        for key, artifact in expected:
            stored = await self._storage.get_artifact(key)
            if stored is None or stored.uri != artifact.storage_uri:
                raise KnowledgeIndexIntegrityError("artefato remoto do índice não existe")
            _validate_stored(stored, artifact.sha256, artifact.content_length)
        if verify_reconstruction:
            await self._validate_remote_index(manifest)

    async def _validate_remote_index(self, manifest: KnowledgeIndexManifest) -> None:
        directory = self._build_directory(manifest.corpus_version)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".remote-index.part.{uuid.uuid4().hex}"
        try:
            stored = await self._storage.download_artifact(
                self._index_key(manifest.corpus_version), temporary
            )
            artifact = manifest.index_artifact
            if stored.uri != artifact.storage_uri:
                raise KnowledgeIndexIntegrityError("download do índice retornou URI inesperada")
            _validate_stored(stored, artifact.sha256, artifact.content_length)
            validate_file(
                temporary,
                sha256=artifact.sha256,
                content_length=artifact.content_length,
            )
            await asyncio.to_thread(
                validate_faiss_index,
                temporary,
                dimensions=manifest.embedding_dimensions,
                chunk_count=manifest.chunk_count,
            )
        finally:
            temporary.unlink(missing_ok=True)
        log_event(
            self._logger,
            logging.INFO,
            "knowledge_index_reconstruction_validated",
            corpus_version=manifest.corpus_version,
            index_version=manifest.index_version,
            chunk_count=manifest.chunk_count,
        )

    def _validate_manifest_identity(
        self,
        manifest: KnowledgeIndexManifest,
        *,
        documents: tuple[IndexDocument, ...],
        corpus_sha256: str,
        corpus_version: str,
        source: EmbeddingManifest,
    ) -> None:
        if (
            manifest.index_version != self._index_version
            or manifest.corpus_version != corpus_version
            or manifest.corpus_sha256 != corpus_sha256
            or manifest.documents != documents
            or manifest.embedding_provider != source.embedding_provider
            or manifest.embedding_model != source.embedding_model
            or manifest.embedding_dimensions != source.embedding_dimensions
            or manifest.embedding_task_type != source.embedding_task_type
            or manifest.embedding_version != source.embedding_version
            or manifest.chunking_version != source.chunking_version
        ):
            raise KnowledgeIndexIntegrityError("manifesto remoto pertence a outro corpus")

    async def _read_manifest(self, key: str) -> KnowledgeIndexManifest | None:
        payload = await self._storage.read_artifact(key, max_size_bytes=_MAX_MANIFEST_BYTES)
        if payload is None:
            return None
        try:
            return KnowledgeIndexManifest.model_validate_json(payload)
        except ValidationError as error:
            raise KnowledgeIndexIntegrityError("manifesto remoto do índice é inválido") from error

    async def _ensure_latest(self, manifest: KnowledgeIndexManifest) -> None:
        latest = await self._read_manifest(self._latest_key())
        if latest == manifest:
            return
        await self._write_latest(manifest, self._build_directory(manifest.corpus_version))

    async def _write_latest(self, manifest: KnowledgeIndexManifest, directory: Path) -> None:
        latest_path = directory / ".latest.json"
        write_json_atomic(latest_path, manifest.model_dump_json())
        try:
            sha256 = _sha256(latest_path)
            await self._storage.upload_artifact(
                key=self._latest_key(),
                path=latest_path,
                content_type="application/json; charset=utf-8",
                sha256=sha256,
                overwrite=True,
            )
        finally:
            latest_path.unlink(missing_ok=True)

    def _build_directory(self, corpus_version: str) -> Path:
        return (
            self._settings.indexing_cache_directory
            / "builds"
            / corpus_version
            / self._index_version
        )

    def _clear_local_build(self, corpus_version: str) -> None:
        directory = self._build_directory(corpus_version)
        for name in ("knowledge.index", "chunks.jsonl", "vector-map.jsonl", ".manifest.json"):
            (directory / name).unlink(missing_ok=True)
        if directory.exists():
            for temporary in directory.glob(".*.tmp"):
                temporary.unlink(missing_ok=True)
            for temporary in directory.glob("*.part.*"):
                temporary.unlink(missing_ok=True)

    def _chunks_key(self, manifest: EmbeddingManifest) -> str:
        return (
            f"{self._settings.storage_processed_prefix}/chunks/{manifest.document_id}/"
            f"{manifest.document_sha256}/{manifest.extraction_version}/"
            f"{manifest.chunking_version}/chunks.jsonl"
        )

    def _embeddings_key(self, manifest: EmbeddingManifest) -> str:
        return (
            f"{self._settings.storage_processed_prefix}/embeddings/{manifest.document_id}/"
            f"{manifest.document_sha256}/{manifest.extraction_version}/"
            f"{manifest.chunking_version}/{manifest.embedding_version}/"
            f"{manifest.embedding_model}/embeddings.jsonl"
        )

    def _version_prefix(self, corpus_version: str) -> str:
        return (
            f"{self._settings.storage_knowledge_index_prefix}/versions/"
            f"{corpus_version}/{self._index_version}"
        )

    def _index_key(self, corpus_version: str) -> str:
        return f"{self._version_prefix(corpus_version)}/knowledge.index"

    def _chunks_output_key(self, corpus_version: str) -> str:
        return f"{self._version_prefix(corpus_version)}/chunks.jsonl"

    def _vector_map_key(self, corpus_version: str) -> str:
        return f"{self._version_prefix(corpus_version)}/vector-map.jsonl"

    def _manifest_key(self, corpus_version: str) -> str:
        return f"{self._version_prefix(corpus_version)}/manifest.json"

    def _latest_key(self) -> str:
        return f"{self._settings.storage_knowledge_index_prefix}/latest.json"

    def _log_completed(
        self,
        manifest: KnowledgeIndexManifest,
        started: float,
        *,
        unchanged: bool,
        cache_hits: int,
    ) -> None:
        log_event(
            self._logger,
            logging.INFO,
            "knowledge_index_completed",
            corpus_version=manifest.corpus_version,
            corpus_sha256=manifest.corpus_sha256,
            index_version=manifest.index_version,
            document_count=manifest.document_count,
            chunk_count=manifest.chunk_count,
            embedding_model=manifest.embedding_model,
            embedding_dimensions=manifest.embedding_dimensions,
            cache_hits=cache_hits,
            unchanged=unchanged,
            duration_ms=round((self._monotonic() - started) * 1000),
        )


def _artifact(stored: StoredArtifact, built: BuiltFile) -> IndexArtifact:
    _validate_stored(stored, built.sha256, built.content_length)
    return IndexArtifact(
        storage_provider=stored.provider,
        storage_uri=stored.uri,
        sha256=built.sha256,
        content_length=built.content_length,
    )


def _validate_stored(stored: StoredArtifact, sha256: str, size: int) -> None:
    if stored.sha256 != sha256 or stored.size != size:
        raise KnowledgeIndexIntegrityError("artefato remoto do índice diverge do resultado local")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()
