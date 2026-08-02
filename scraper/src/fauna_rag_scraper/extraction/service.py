"""Orquestração incremental, retomada local e publicação da extração."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.extraction.cache import ExtractionCache
from fauna_rag_scraper.extraction.extractor import PdfExtractor, PdfPageExtractor
from fauna_rag_scraper.extraction.io import (
    ExtractionStateError,
    append_page,
    inspect_pages,
    load_checkpoint,
    reconcile_checkpoint,
    repair_partial_last_line,
    write_checkpoint,
)
from fauna_rag_scraper.extraction.models import (
    EXTRACTION_VERSION,
    ExtractedPage,
    ExtractionCheckpoint,
    ExtractionManifest,
    ExtractionRun,
    manifest_matches_download,
    same_extraction_artifact,
)
from fauna_rag_scraper.jsonl import write_json_atomic
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage, StoredArtifact

_MAX_MANIFEST_BYTES = 1024 * 1024


class ExtractionIntegrityError(RuntimeError):
    """Artefato remoto ou local diverge da identidade esperada."""


@dataclass(frozen=True, slots=True)
class _ItemResult:
    manifest: ExtractionManifest | None = None
    extracted: bool = False
    resumed: bool = False
    unchanged: bool = False
    resumed_pages: int = 0
    error_code: str | None = None


class ExtractionService:
    """Extrai documentos sequencialmente e publica somente resultados completos."""

    def __init__(
        self,
        *,
        settings: ScraperSettings,
        storage: ExtractionArtifactStorage,
        logger: logging.Logger,
        extractor: PdfExtractor | None = None,
        now: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        extraction_version: str = EXTRACTION_VERSION,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._logger = logger
        self._extractor = extractor or PdfPageExtractor()
        self._now = now or (lambda: datetime.now(UTC))
        self._monotonic = monotonic
        self._version = extraction_version
        self._cache = ExtractionCache(
            root=settings.extraction_cache_directory,
            storage=storage,
            logger=logger,
        )

    async def run(
        self,
        manifests: list[DownloadManifest],
        *,
        force: bool = False,
    ) -> ExtractionRun:
        outcomes: list[_ItemResult] = []
        for manifest in manifests:
            outcomes.append(await self._process_document(manifest, force=force))

        completed = tuple(outcome.manifest for outcome in outcomes if outcome.manifest is not None)
        return ExtractionRun(
            manifests=completed,
            attempted_count=len(manifests),
            extracted_count=sum(outcome.extracted for outcome in outcomes),
            resumed_count=sum(outcome.resumed for outcome in outcomes),
            unchanged_count=sum(outcome.unchanged for outcome in outcomes),
            failed_count=sum(outcome.error_code is not None for outcome in outcomes),
            successful_pages=sum(
                outcome.manifest.successful_pages
                for outcome in outcomes
                if outcome.manifest is not None
            ),
            empty_pages=sum(
                outcome.manifest.empty_pages for outcome in outcomes if outcome.manifest is not None
            ),
            failed_pages=sum(
                outcome.manifest.failed_pages
                for outcome in outcomes
                if outcome.manifest is not None
            ),
            resumed_pages=sum(outcome.resumed_pages for outcome in outcomes),
        )

    async def _process_document(
        self,
        download: DownloadManifest,
        *,
        force: bool,
    ) -> _ItemResult:
        started = self._monotonic()
        log_event(
            self._logger,
            logging.INFO,
            "pdf_extraction_started",
            document_id=download.document_id,
            document_sha256=download.sha256,
            extraction_version=self._version,
            force=force,
        )
        try:
            if not force:
                existing = await self._read_version_manifest(download)
                if existing is not None:
                    await self._validate_published_manifest(existing, download)
                    await self._ensure_latest(existing, download)
                    self._log_completed(existing, started, resumed_pages=0, unchanged=True)
                    return _ItemResult(manifest=existing, unchanged=True)
            else:
                self._clear_local_progress(download)

            pdf_path, _cache_hit = await self._cache.materialize(download)
            opened = self._extractor.open(pdf_path)
            try:
                total_pages = opened.page_count
                pages_path, checkpoint_path = self._local_paths(download)
                repaired = repair_partial_last_line(pages_path)
                progress = inspect_pages(
                    pages_path,
                    document_id=download.document_id,
                    document_sha256=download.sha256,
                    extraction_version=self._version,
                    total_pages=total_pages,
                )
                loaded = load_checkpoint(checkpoint_path)
                checkpoint = reconcile_checkpoint(
                    checkpoint=loaded,
                    progress=progress,
                    document_id=download.document_id,
                    document_sha256=download.sha256,
                    extraction_version=self._version,
                    total_pages=total_pages,
                    now=self._now(),
                )
                write_checkpoint(checkpoint_path, checkpoint)
                resumed_pages = checkpoint.next_page_index
                resumed = resumed_pages > 0 and resumed_pages < total_pages
                if loaded is not None:
                    log_event(
                        self._logger,
                        logging.INFO,
                        "extraction_checkpoint_loaded",
                        document_id=download.document_id,
                        document_sha256=download.sha256,
                        next_page_index=checkpoint.next_page_index,
                        total_pages=total_pages,
                        repaired_partial_line=repaired,
                    )
                if resumed:
                    log_event(
                        self._logger,
                        logging.INFO,
                        "pdf_extraction_resumed",
                        document_id=download.document_id,
                        document_sha256=download.sha256,
                        resumed_pages=resumed_pages,
                        extraction_version=self._version,
                    )

                for index in range(checkpoint.next_page_index, total_pages):
                    try:
                        page = opened.extract_page(
                            index,
                            document_id=download.document_id,
                            document_sha256=download.sha256,
                            extraction_version=self._version,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        page = ExtractedPage(
                            document_id=download.document_id,
                            document_sha256=download.sha256,
                            pdf_page_index=index,
                            page_number=index + 1,
                            printed_page_label=None,
                            text="",
                            character_count=0,
                            extraction_status="failed",
                            error_code=type(error).__name__,
                            extraction_version=self._version,
                        )
                        log_event(
                            self._logger,
                            logging.WARNING,
                            "pdf_page_failed",
                            document_id=download.document_id,
                            document_sha256=download.sha256,
                            pdf_page_index=index,
                            error_code=type(error).__name__,
                        )

                    append_page(pages_path, page)
                    successful = checkpoint.successful_pages + (page.extraction_status == "ok")
                    empty = checkpoint.empty_pages + (
                        page.extraction_status == "possible_scanned_page"
                    )
                    failed = checkpoint.failed_pages + (page.extraction_status == "failed")
                    checkpoint = checkpoint.model_copy(
                        update={
                            "status": ("completed" if index + 1 == total_pages else "in_progress"),
                            "next_page_index": index + 1,
                            "successful_pages": successful,
                            "empty_pages": empty,
                            "failed_pages": failed,
                            "updated_at": self._now(),
                        }
                    )
                    write_checkpoint(checkpoint_path, checkpoint)
                    log_event(
                        self._logger,
                        logging.DEBUG,
                        "extraction_checkpoint_saved",
                        document_id=download.document_id,
                        document_sha256=download.sha256,
                        next_page_index=checkpoint.next_page_index,
                        total_pages=total_pages,
                    )
            finally:
                opened.close()

            final_progress = inspect_pages(
                pages_path,
                document_id=download.document_id,
                document_sha256=download.sha256,
                extraction_version=self._version,
                total_pages=total_pages,
            )
            if final_progress.count != total_pages:
                raise ExtractionStateError("pages.jsonl final não cobre todas as páginas")
            pages_sha256, pages_size = _file_sha256(pages_path)
            canonical = await self._publish(
                download=download,
                checkpoint=checkpoint,
                pages_path=pages_path,
                pages_sha256=pages_sha256,
                pages_size=pages_size,
            )
            self._log_completed(
                canonical,
                started,
                resumed_pages=resumed_pages,
                unchanged=False,
            )
            return _ItemResult(
                manifest=canonical,
                extracted=True,
                resumed=resumed,
                resumed_pages=resumed_pages,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log_event(
                self._logger,
                logging.ERROR,
                "pdf_extraction_failed",
                document_id=download.document_id,
                document_sha256=download.sha256,
                extraction_version=self._version,
                error_code=type(error).__name__,
                error_detail=str(error),
                duration_ms=round((self._monotonic() - started) * 1000),
            )
            return _ItemResult(error_code=type(error).__name__)

    async def _publish(
        self,
        *,
        download: DownloadManifest,
        checkpoint: ExtractionCheckpoint,
        pages_path: Path,
        pages_sha256: str,
        pages_size: int,
    ) -> ExtractionManifest:
        if checkpoint.status != "completed":
            raise ExtractionStateError("checkpoint final não está completo")

        pages_key = self._pages_key(download)
        stored_pages = await self._storage.upload_artifact(
            key=pages_key,
            path=pages_path,
            content_type="application/x-ndjson; charset=utf-8",
            sha256=pages_sha256,
            overwrite=False,
        )
        _validate_stored_pages(stored_pages, pages_sha256, pages_size)
        candidate = ExtractionManifest(
            source_id=download.source_id,
            document_id=download.document_id,
            document_sha256=download.sha256,
            title=download.title,
            publisher=download.publisher,
            source_page_url=download.source_page_url,
            pdf_url=download.pdf_url,
            pdf_storage_provider=download.storage_provider,
            pdf_storage_uri=download.storage_uri,
            pdf_storage_version_token=download.storage_version_token,
            pdf_storage_etag=download.storage_etag,
            pdf_storage_crc32c=download.storage_crc32c,
            pdf_content_length=download.content_length,
            extraction_version=self._version,
            status="completed_with_errors" if checkpoint.failed_pages else "completed",
            total_pages=checkpoint.total_pages,
            successful_pages=checkpoint.successful_pages,
            empty_pages=checkpoint.empty_pages,
            failed_pages=checkpoint.failed_pages,
            pages_storage_provider=stored_pages.provider,
            pages_storage_uri=stored_pages.uri,
            pages_sha256=pages_sha256,
            pages_content_length=pages_size,
            started_at=checkpoint.started_at,
            completed_at=self._now(),
        )

        version_key = self._version_manifest_key(download)
        existing = await self._read_manifest_key(version_key)
        if existing is None:
            manifest_path = pages_path.with_name(".extraction-manifest.json")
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
                raise ExtractionIntegrityError("manifesto não foi encontrado após publicação")
        else:
            canonical = existing

        if not same_extraction_artifact(canonical, candidate):
            raise ExtractionIntegrityError(
                "manifesto versionado diverge; incremente extraction_version"
            )

        await self._write_latest(canonical, download, pages_path.parent)
        log_event(
            self._logger,
            logging.INFO,
            "extraction_artifacts_published",
            document_id=download.document_id,
            document_sha256=download.sha256,
            pages_storage_uri=canonical.pages_storage_uri,
            extraction_version=self._version,
        )
        return canonical

    async def _ensure_latest(
        self,
        canonical: ExtractionManifest,
        download: DownloadManifest,
    ) -> None:
        latest = await self._read_manifest_key(self._latest_manifest_key(download))
        if latest == canonical:
            return
        pages_path, _checkpoint_path = self._local_paths(download)
        await self._write_latest(canonical, download, pages_path.parent)

    async def _write_latest(
        self,
        canonical: ExtractionManifest,
        download: DownloadManifest,
        temporary_directory: Path,
    ) -> None:
        latest_path = temporary_directory / ".extraction-latest.json"
        write_json_atomic(latest_path, canonical.model_dump_json())
        try:
            latest_sha256, _size = _file_sha256(latest_path)
            await self._storage.upload_artifact(
                key=self._latest_manifest_key(download),
                path=latest_path,
                content_type="application/json; charset=utf-8",
                sha256=latest_sha256,
                overwrite=True,
            )
        finally:
            latest_path.unlink(missing_ok=True)

    async def _read_version_manifest(
        self,
        download: DownloadManifest,
    ) -> ExtractionManifest | None:
        manifest = await self._read_manifest_key(self._version_manifest_key(download))
        if manifest is not None and not manifest_matches_download(manifest, download):
            raise ExtractionIntegrityError("manifesto remoto pertence a outro PDF")
        if manifest is not None and manifest.extraction_version != self._version:
            raise ExtractionIntegrityError("manifesto remoto pertence a outra versão")
        return manifest

    async def _read_manifest_key(self, key: str) -> ExtractionManifest | None:
        payload = await self._storage.read_artifact(key, max_size_bytes=_MAX_MANIFEST_BYTES)
        if payload is None:
            return None
        try:
            return ExtractionManifest.model_validate_json(payload)
        except ValidationError as error:
            raise ExtractionIntegrityError("manifesto remoto é inválido") from error

    async def _validate_published_manifest(
        self,
        manifest: ExtractionManifest,
        download: DownloadManifest,
    ) -> None:
        if not manifest_matches_download(manifest, download):
            raise ExtractionIntegrityError("manifesto remoto pertence a outro PDF")
        stored = await self._storage.get_artifact(self._pages_key(download))
        if stored is None:
            raise ExtractionIntegrityError("pages.jsonl remoto não existe")
        if stored.uri != manifest.pages_storage_uri:
            raise ExtractionIntegrityError("manifesto aponta para pages.jsonl inesperado")
        _validate_stored_pages(
            stored,
            manifest.pages_sha256,
            manifest.pages_content_length,
        )

    def _local_paths(self, download: DownloadManifest) -> tuple[Path, Path]:
        directory = (
            self._settings.extraction_cache_directory
            / download.document_id
            / download.sha256
            / self._version
        )
        return directory / "pages.jsonl", directory / "checkpoint.json"

    def _clear_local_progress(self, download: DownloadManifest) -> None:
        pages_path, checkpoint_path = self._local_paths(download)
        pages_path.unlink(missing_ok=True)
        checkpoint_path.unlink(missing_ok=True)
        pages_path.with_name(".extraction-manifest.json").unlink(missing_ok=True)
        pages_path.with_name(".extraction-latest.json").unlink(missing_ok=True)
        if pages_path.parent.exists():
            for pattern in (".*.tmp", "*.part.*"):
                for temporary in pages_path.parent.glob(pattern):
                    if temporary.is_file():
                        temporary.unlink(missing_ok=True)

    def _pages_key(self, download: DownloadManifest) -> str:
        prefix = self._settings.storage_processed_prefix
        return (
            f"{prefix}/pages/{download.document_id}/{download.sha256}/{self._version}/pages.jsonl"
        )

    def _version_manifest_key(self, download: DownloadManifest) -> str:
        prefix = self._settings.storage_extraction_manifest_prefix
        return f"{prefix}/{download.document_id}/{download.sha256}/{self._version}.json"

    def _latest_manifest_key(self, download: DownloadManifest) -> str:
        prefix = self._settings.storage_extraction_manifest_prefix
        return f"{prefix}/{download.document_id}/latest.json"

    def _log_completed(
        self,
        manifest: ExtractionManifest,
        started: float,
        *,
        resumed_pages: int,
        unchanged: bool,
    ) -> None:
        log_event(
            self._logger,
            logging.INFO,
            "pdf_extraction_completed",
            document_id=manifest.document_id,
            document_sha256=manifest.document_sha256,
            total_pages=manifest.total_pages,
            successful_pages=manifest.successful_pages,
            empty_pages=manifest.empty_pages,
            failed_pages=manifest.failed_pages,
            resumed_pages=resumed_pages,
            duration_ms=round((self._monotonic() - started) * 1000),
            extraction_version=manifest.extraction_version,
            unchanged=unchanged,
        )


def _file_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    if size <= 0:
        raise ExtractionIntegrityError("artefato local está vazio")
    return digest.hexdigest(), size


def _validate_stored_pages(stored: StoredArtifact, sha256: str, size: int) -> None:
    if stored.sha256 != sha256 or stored.size != size:
        raise ExtractionIntegrityError("pages.jsonl remoto diverge do resultado local")
