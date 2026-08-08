"""Orquestração incremental, retomada e publicação do chunking."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from fauna_rag_scraper.chunking.cache import ChunkingInputCache
from fauna_rag_scraper.chunking.chunker import ChunkDraft, ChunkingConfig, PageChunker
from fauna_rag_scraper.chunking.io import (
    ChunkingStateError,
    append_chunks,
    inspect_chunks,
    load_checkpoint,
    reconcile_checkpoint,
    repair_partial_last_line,
    truncate_chunks,
    write_checkpoint,
)
from fauna_rag_scraper.chunking.models import (
    CHUNKING_VERSION,
    ChunkingCheckpoint,
    ChunkingManifest,
    ChunkingRun,
    TextChunk,
    manifest_matches_extraction,
    same_chunking_artifact,
)
from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.extraction.models import ExtractedPage, ExtractionManifest
from fauna_rag_scraper.jsonl import write_json_atomic
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage, StoredArtifact

_MAX_MANIFEST_BYTES = 1024 * 1024


class ChunkingIntegrityError(RuntimeError):
    """Entrada, progresso ou artefato remoto diverge da identidade esperada."""


class Chunker(Protocol):
    config: ChunkingConfig

    def split(self, text: str) -> tuple[ChunkDraft, ...]: ...


@dataclass(frozen=True, slots=True)
class _ItemResult:
    manifest: ChunkingManifest | None = None
    chunked: bool = False
    resumed: bool = False
    unchanged: bool = False
    resumed_pages: int = 0
    error_code: str | None = None


class ChunkingService:
    """Transforma pages.jsonl em chunks citáveis, documento por documento."""

    def __init__(
        self,
        *,
        settings: ScraperSettings,
        storage: ExtractionArtifactStorage,
        logger: logging.Logger,
        chunker: Chunker | None = None,
        now: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        chunking_version: str = CHUNKING_VERSION,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._logger = logger
        self._now = now or (lambda: datetime.now(UTC))
        self._monotonic = monotonic
        self._version = chunking_version
        self._chunker = chunker or PageChunker(
            ChunkingConfig(
                target_tokens=settings.chunk_target_tokens,
                max_tokens=settings.chunk_max_tokens,
                overlap_tokens=settings.chunk_overlap_tokens,
            )
        )
        self._cache = ChunkingInputCache(
            root=settings.chunking_cache_directory,
            storage=storage,
            logger=logger,
        )

    async def run(
        self,
        manifests: list[ExtractionManifest],
        *,
        force: bool = False,
    ) -> ChunkingRun:
        outcomes: list[_ItemResult] = []
        for manifest in manifests:
            outcomes.append(await self._process_document(manifest, force=force))
        completed = tuple(outcome.manifest for outcome in outcomes if outcome.manifest is not None)
        return ChunkingRun(
            manifests=completed,
            attempted_count=len(manifests),
            chunked_count=sum(outcome.chunked for outcome in outcomes),
            resumed_count=sum(outcome.resumed for outcome in outcomes),
            unchanged_count=sum(outcome.unchanged for outcome in outcomes),
            failed_count=sum(outcome.error_code is not None for outcome in outcomes),
            chunk_count=sum(manifest.chunk_count for manifest in completed),
            chunked_pages=sum(manifest.chunked_pages for manifest in completed),
            skipped_pages=sum(manifest.skipped_pages for manifest in completed),
            resumed_pages=sum(outcome.resumed_pages for outcome in outcomes),
        )

    async def _process_document(
        self,
        extraction: ExtractionManifest,
        *,
        force: bool,
    ) -> _ItemResult:
        started = self._monotonic()
        log_event(
            self._logger,
            logging.INFO,
            "chunking_started",
            document_id=extraction.document_id,
            document_sha256=extraction.document_sha256,
            extraction_version=extraction.extraction_version,
            chunking_version=self._version,
            force=force,
        )
        try:
            if not force:
                existing = await self._read_version_manifest(extraction)
                if existing is not None:
                    await self._validate_published_manifest(existing, extraction)
                    await self._ensure_latest(existing, extraction)
                    self._log_completed(existing, started, resumed_pages=0, unchanged=True)
                    return _ItemResult(manifest=existing, unchanged=True)
            else:
                self._clear_local_progress(extraction)

            pages_path, _cache_hit = await self._cache.materialize(
                extraction,
                key=self._pages_key(extraction),
            )
            chunks_path, checkpoint_path = self._local_paths(extraction)
            repaired = repair_partial_last_line(chunks_path)
            progress_count = inspect_chunks(
                chunks_path,
                document_id=extraction.document_id,
                document_sha256=extraction.document_sha256,
                extraction_version=extraction.extraction_version,
                chunking_version=self._version,
            )
            loaded = load_checkpoint(checkpoint_path)
            if loaded is None and progress_count:
                truncate_chunks(chunks_path, 0)
                progress_count = 0
            elif loaded is not None and progress_count > loaded.chunk_count:
                truncate_chunks(chunks_path, loaded.chunk_count)
                progress_count = loaded.chunk_count

            checkpoint = reconcile_checkpoint(
                checkpoint=loaded,
                chunk_count=progress_count,
                document_id=extraction.document_id,
                document_sha256=extraction.document_sha256,
                extraction_version=extraction.extraction_version,
                chunking_version=self._version,
                pages_sha256=extraction.pages_sha256,
                total_pages=extraction.total_pages,
                now=self._now(),
            )
            write_checkpoint(checkpoint_path, checkpoint)
            resumed_pages = checkpoint.next_page_index
            resumed = 0 < resumed_pages < extraction.total_pages
            if loaded is not None:
                log_event(
                    self._logger,
                    logging.INFO,
                    "chunking_checkpoint_loaded",
                    document_id=extraction.document_id,
                    document_sha256=extraction.document_sha256,
                    next_page_index=checkpoint.next_page_index,
                    chunk_count=checkpoint.chunk_count,
                    repaired_partial_line=repaired,
                )
            if resumed:
                log_event(
                    self._logger,
                    logging.INFO,
                    "chunking_resumed",
                    document_id=extraction.document_id,
                    document_sha256=extraction.document_sha256,
                    resumed_pages=resumed_pages,
                    chunking_version=self._version,
                )

            seen_pages = self._process_pages(
                extraction=extraction,
                pages_path=pages_path,
                chunks_path=chunks_path,
                checkpoint_path=checkpoint_path,
                checkpoint=checkpoint,
            )
            checkpoint = load_checkpoint(checkpoint_path)
            if checkpoint is None or checkpoint.status != "completed":
                raise ChunkingStateError("checkpoint final não está completo")
            if seen_pages != extraction.total_pages:
                raise ChunkingStateError("pages.jsonl não cobre o total declarado")
            final_count = inspect_chunks(
                chunks_path,
                document_id=extraction.document_id,
                document_sha256=extraction.document_sha256,
                extraction_version=extraction.extraction_version,
                chunking_version=self._version,
            )
            if final_count != checkpoint.chunk_count or final_count <= 0:
                raise ChunkingStateError("chunks.jsonl final está vazio ou incompleto")
            chunks_sha256, chunks_size = _file_sha256(chunks_path)
            canonical = await self._publish(
                extraction=extraction,
                checkpoint=checkpoint,
                chunks_path=chunks_path,
                chunks_sha256=chunks_sha256,
                chunks_size=chunks_size,
            )
            self._log_completed(
                canonical,
                started,
                resumed_pages=resumed_pages,
                unchanged=False,
            )
            return _ItemResult(
                manifest=canonical,
                chunked=True,
                resumed=resumed,
                resumed_pages=resumed_pages,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log_event(
                self._logger,
                logging.ERROR,
                "chunking_failed",
                document_id=extraction.document_id,
                document_sha256=extraction.document_sha256,
                extraction_version=extraction.extraction_version,
                chunking_version=self._version,
                error_code=type(error).__name__,
                error_detail=str(error),
                duration_ms=round((self._monotonic() - started) * 1000),
            )
            return _ItemResult(error_code=type(error).__name__)

    def _process_pages(
        self,
        *,
        extraction: ExtractionManifest,
        pages_path: Path,
        chunks_path: Path,
        checkpoint_path: Path,
        checkpoint: ChunkingCheckpoint,
    ) -> int:
        seen_pages = 0
        try:
            source = pages_path.open("r", encoding="utf-8")
        except OSError as error:
            raise ChunkingStateError("não foi possível abrir pages.jsonl") from error
        with source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    raise ChunkingStateError(f"linha vazia em pages.jsonl: {line_number}")
                try:
                    page = ExtractedPage.model_validate_json(line)
                except ValidationError as error:
                    raise ChunkingStateError(
                        f"página inválida em pages.jsonl: {line_number}"
                    ) from error
                self._validate_page(page, extraction, expected_index=seen_pages)
                seen_pages += 1
                if page.pdf_page_index < checkpoint.next_page_index:
                    continue

                chunks = self._chunks_for_page(page, extraction, checkpoint.chunk_count)
                if page.extraction_status == "ok" and not chunks:
                    raise ChunkingStateError("página com texto não gerou chunks")
                append_chunks(chunks_path, chunks)
                chunked = bool(chunks)
                checkpoint = checkpoint.model_copy(
                    update={
                        "status": (
                            "completed"
                            if page.pdf_page_index + 1 == extraction.total_pages
                            else "in_progress"
                        ),
                        "next_page_index": page.pdf_page_index + 1,
                        "chunked_pages": checkpoint.chunked_pages + chunked,
                        "skipped_pages": checkpoint.skipped_pages + (not chunked),
                        "chunk_count": checkpoint.chunk_count + len(chunks),
                        "updated_at": self._now(),
                    }
                )
                write_checkpoint(checkpoint_path, checkpoint)
                log_event(
                    self._logger,
                    logging.DEBUG,
                    "chunking_checkpoint_saved",
                    document_id=extraction.document_id,
                    document_sha256=extraction.document_sha256,
                    next_page_index=checkpoint.next_page_index,
                    chunk_count=checkpoint.chunk_count,
                )
        return seen_pages

    def _chunks_for_page(
        self,
        page: ExtractedPage,
        extraction: ExtractionManifest,
        first_chunk_index: int,
    ) -> tuple[TextChunk, ...]:
        if page.extraction_status != "ok":
            return ()
        drafts = self._chunker.split(page.text)
        chunks: list[TextChunk] = []
        for page_chunk_index, draft in enumerate(drafts):
            if draft.estimated_token_count > self._chunker.config.max_tokens:
                raise ChunkingStateError("chunk excede o limite configurado")
            text_sha256 = hashlib.sha256(draft.text.encode("utf-8")).hexdigest()
            chunk_index = first_chunk_index + page_chunk_index
            chunks.append(
                TextChunk(
                    chunk_id=(
                        f"{extraction.document_id}-{extraction.document_sha256[:12]}-"
                        f"p{page.page_number:04d}-c{page_chunk_index:03d}"
                    ),
                    chunk_index=chunk_index,
                    page_chunk_index=page_chunk_index,
                    document_id=extraction.document_id,
                    document_sha256=extraction.document_sha256,
                    title=extraction.title,
                    pdf_page_index_start=page.pdf_page_index,
                    pdf_page_index_end=page.pdf_page_index,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    printed_page_label=page.printed_page_label,
                    text=draft.text,
                    text_sha256=text_sha256,
                    character_count=len(draft.text),
                    estimated_token_count=draft.estimated_token_count,
                    source_url=extraction.pdf_url,
                    common_names=draft.common_names,
                    scientific_names=draft.scientific_names,
                    section=draft.section,
                    extraction_version=extraction.extraction_version,
                    chunking_version=self._version,
                )
            )
        return tuple(chunks)

    @staticmethod
    def _validate_page(
        page: ExtractedPage,
        extraction: ExtractionManifest,
        *,
        expected_index: int,
    ) -> None:
        if (
            page.document_id != extraction.document_id
            or page.document_sha256 != extraction.document_sha256
            or page.extraction_version != extraction.extraction_version
        ):
            raise ChunkingStateError("página pertence a outra extração")
        if page.pdf_page_index != expected_index:
            raise ChunkingStateError("pages.jsonl contém lacuna ou duplicata")
        if expected_index >= extraction.total_pages:
            raise ChunkingStateError("pages.jsonl excede o total declarado")

    async def _publish(
        self,
        *,
        extraction: ExtractionManifest,
        checkpoint: ChunkingCheckpoint,
        chunks_path: Path,
        chunks_sha256: str,
        chunks_size: int,
    ) -> ChunkingManifest:
        chunks_key = self._chunks_key(extraction)
        stored_chunks = await self._storage.upload_artifact(
            key=chunks_key,
            path=chunks_path,
            content_type="application/x-ndjson; charset=utf-8",
            sha256=chunks_sha256,
            overwrite=False,
        )
        _validate_stored_chunks(stored_chunks, chunks_sha256, chunks_size)
        config = self._chunker.config
        candidate = ChunkingManifest(
            source_id=extraction.source_id,
            document_id=extraction.document_id,
            document_sha256=extraction.document_sha256,
            title=extraction.title,
            source_url=extraction.pdf_url,
            extraction_version=extraction.extraction_version,
            extraction_status=extraction.status,
            pages_storage_provider=extraction.pages_storage_provider,
            pages_storage_uri=extraction.pages_storage_uri,
            pages_sha256=extraction.pages_sha256,
            pages_content_length=extraction.pages_content_length,
            chunking_version=self._version,
            target_tokens=config.target_tokens,
            max_tokens=config.max_tokens,
            overlap_tokens=config.overlap_tokens,
            status=("completed_with_skipped_pages" if checkpoint.skipped_pages else "completed"),
            total_pages=checkpoint.total_pages,
            chunked_pages=checkpoint.chunked_pages,
            skipped_pages=checkpoint.skipped_pages,
            chunk_count=checkpoint.chunk_count,
            chunks_storage_provider=stored_chunks.provider,
            chunks_storage_uri=stored_chunks.uri,
            chunks_sha256=chunks_sha256,
            chunks_content_length=chunks_size,
            started_at=checkpoint.started_at,
            completed_at=self._now(),
        )

        version_key = self._version_manifest_key(extraction)
        existing = await self._read_manifest_key(version_key)
        if existing is None:
            manifest_path = chunks_path.with_name(".chunking-manifest.json")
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
                raise ChunkingIntegrityError("manifesto não foi encontrado após publicação")
        else:
            canonical = existing
        if not same_chunking_artifact(canonical, candidate):
            raise ChunkingIntegrityError(
                "manifesto versionado diverge; incremente chunking_version"
            )
        await self._write_latest(canonical, extraction, chunks_path.parent)
        log_event(
            self._logger,
            logging.INFO,
            "chunking_artifacts_published",
            document_id=extraction.document_id,
            document_sha256=extraction.document_sha256,
            chunks_storage_uri=canonical.chunks_storage_uri,
            chunking_version=self._version,
        )
        return canonical

    async def _read_version_manifest(
        self,
        extraction: ExtractionManifest,
    ) -> ChunkingManifest | None:
        manifest = await self._read_manifest_key(self._version_manifest_key(extraction))
        if manifest is None:
            return None
        if not manifest_matches_extraction(manifest, extraction):
            raise ChunkingIntegrityError("manifesto remoto pertence a outra extração")
        config = self._chunker.config
        if (
            manifest.chunking_version != self._version
            or manifest.target_tokens != config.target_tokens
            or manifest.max_tokens != config.max_tokens
            or manifest.overlap_tokens != config.overlap_tokens
        ):
            raise ChunkingIntegrityError("configuração diverge; incremente chunking_version")
        return manifest

    async def _read_manifest_key(self, key: str) -> ChunkingManifest | None:
        payload = await self._storage.read_artifact(key, max_size_bytes=_MAX_MANIFEST_BYTES)
        if payload is None:
            return None
        try:
            return ChunkingManifest.model_validate_json(payload)
        except ValidationError as error:
            raise ChunkingIntegrityError("manifesto remoto de chunking é inválido") from error

    async def _validate_published_manifest(
        self,
        manifest: ChunkingManifest,
        extraction: ExtractionManifest,
    ) -> None:
        if not manifest_matches_extraction(manifest, extraction):
            raise ChunkingIntegrityError("manifesto remoto pertence a outra extração")
        stored = await self._storage.get_artifact(self._chunks_key(extraction))
        if stored is None:
            raise ChunkingIntegrityError("chunks.jsonl remoto não existe")
        if stored.uri != manifest.chunks_storage_uri:
            raise ChunkingIntegrityError("manifesto aponta para chunks.jsonl inesperado")
        _validate_stored_chunks(
            stored,
            manifest.chunks_sha256,
            manifest.chunks_content_length,
        )

    async def _ensure_latest(
        self,
        canonical: ChunkingManifest,
        extraction: ExtractionManifest,
    ) -> None:
        latest = await self._read_manifest_key(self._latest_manifest_key(extraction))
        if latest == canonical:
            return
        chunks_path, _checkpoint_path = self._local_paths(extraction)
        await self._write_latest(canonical, extraction, chunks_path.parent)

    async def _write_latest(
        self,
        canonical: ChunkingManifest,
        extraction: ExtractionManifest,
        temporary_directory: Path,
    ) -> None:
        latest_path = temporary_directory / ".chunking-latest.json"
        write_json_atomic(latest_path, canonical.model_dump_json())
        try:
            latest_sha256, _size = _file_sha256(latest_path)
            await self._storage.upload_artifact(
                key=self._latest_manifest_key(extraction),
                path=latest_path,
                content_type="application/json; charset=utf-8",
                sha256=latest_sha256,
                overwrite=True,
            )
        finally:
            latest_path.unlink(missing_ok=True)

    def _local_paths(self, extraction: ExtractionManifest) -> tuple[Path, Path]:
        directory = (
            self._settings.chunking_cache_directory
            / extraction.document_id
            / extraction.document_sha256
            / extraction.extraction_version
            / self._version
        )
        return directory / "chunks.jsonl", directory / "checkpoint.json"

    def _clear_local_progress(self, extraction: ExtractionManifest) -> None:
        chunks_path, checkpoint_path = self._local_paths(extraction)
        chunks_path.unlink(missing_ok=True)
        checkpoint_path.unlink(missing_ok=True)
        chunks_path.with_name(".chunking-manifest.json").unlink(missing_ok=True)
        chunks_path.with_name(".chunking-latest.json").unlink(missing_ok=True)
        if chunks_path.parent.exists():
            for temporary in chunks_path.parent.glob(".*.tmp"):
                if temporary.is_file():
                    temporary.unlink(missing_ok=True)

    def _pages_key(self, extraction: ExtractionManifest) -> str:
        prefix = self._settings.storage_processed_prefix
        return (
            f"{prefix}/pages/{extraction.document_id}/{extraction.document_sha256}/"
            f"{extraction.extraction_version}/pages.jsonl"
        )

    def _chunks_key(self, extraction: ExtractionManifest) -> str:
        prefix = self._settings.storage_processed_prefix
        return (
            f"{prefix}/chunks/{extraction.document_id}/{extraction.document_sha256}/"
            f"{extraction.extraction_version}/{self._version}/chunks.jsonl"
        )

    def _version_manifest_key(self, extraction: ExtractionManifest) -> str:
        prefix = self._settings.storage_chunking_manifest_prefix
        return (
            f"{prefix}/{extraction.document_id}/{extraction.document_sha256}/"
            f"{extraction.extraction_version}/{self._version}.json"
        )

    def _latest_manifest_key(self, extraction: ExtractionManifest) -> str:
        prefix = self._settings.storage_chunking_manifest_prefix
        return f"{prefix}/{extraction.document_id}/latest.json"

    def _log_completed(
        self,
        manifest: ChunkingManifest,
        started: float,
        *,
        resumed_pages: int,
        unchanged: bool,
    ) -> None:
        log_event(
            self._logger,
            logging.INFO,
            "chunking_completed",
            document_id=manifest.document_id,
            document_sha256=manifest.document_sha256,
            total_pages=manifest.total_pages,
            chunked_pages=manifest.chunked_pages,
            skipped_pages=manifest.skipped_pages,
            chunk_count=manifest.chunk_count,
            resumed_pages=resumed_pages,
            duration_ms=round((self._monotonic() - started) * 1000),
            extraction_version=manifest.extraction_version,
            chunking_version=manifest.chunking_version,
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
        raise ChunkingIntegrityError("artefato local está vazio")
    return digest.hexdigest(), size


def _validate_stored_chunks(stored: StoredArtifact, sha256: str, size: int) -> None:
    if stored.sha256 != sha256 or stored.size != size:
        raise ChunkingIntegrityError("chunks.jsonl remoto diverge do resultado local")
