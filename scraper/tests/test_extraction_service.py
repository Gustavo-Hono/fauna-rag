from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.extraction.io import append_page, write_checkpoint
from fauna_rag_scraper.extraction.models import (
    ExtractedPage,
    ExtractionCheckpoint,
)
from fauna_rag_scraper.extraction.service import ExtractionService
from fauna_rag_scraper.logging import configure_logging
from pdf_fixtures import (
    DOCUMENT_ID,
    MemoryArtifactStorage,
    create_pdf,
    download_manifest,
)


def _settings(tmp_path: Path) -> ScraperSettings:
    return ScraperSettings.model_construct(
        app_env="test",
        log_level="CRITICAL",
        concurrency=1,
        delay_seconds=0,
        timeout_seconds=1,
        max_attempts=1,
        extraction_cache_directory=tmp_path / "cache",
        storage_processed_prefix="processed",
        storage_extraction_manifest_prefix="manifests/extractions",
    )


class FakeDocument:
    def __init__(
        self,
        total_pages: int,
        calls: list[int],
        *,
        fail_at: set[int] | None = None,
        cancel_at: int | None = None,
    ) -> None:
        self.page_count = total_pages
        self.calls = calls
        self.fail_at = fail_at or set()
        self.cancel_at = cancel_at

    def extract_page(
        self,
        index: int,
        *,
        document_id: str,
        document_sha256: str,
        extraction_version: str,
    ) -> ExtractedPage:
        self.calls.append(index)
        if index == self.cancel_at:
            raise asyncio.CancelledError
        if index in self.fail_at:
            raise RuntimeError("broken page")
        text = f"Página {index}"
        return ExtractedPage(
            document_id=document_id,
            document_sha256=document_sha256,
            pdf_page_index=index,
            page_number=index + 1,
            text=text,
            character_count=len(text),
            extraction_status="ok",
            extraction_version=extraction_version,
        )

    def close(self) -> None:
        return None


class FakeExtractor:
    def __init__(
        self,
        total_pages: int,
        *,
        fail_at: set[int] | None = None,
        cancel_at: int | None = None,
    ) -> None:
        self.total_pages = total_pages
        self.fail_at = fail_at
        self.cancel_at = cancel_at
        self.calls: list[int] = []
        self.open_count = 0

    def open(self, path: Path) -> FakeDocument:
        del path
        self.open_count += 1
        return FakeDocument(
            self.total_pages,
            self.calls,
            fail_at=self.fail_at,
            cancel_at=self.cancel_at,
        )


def _keys(manifest_sha: str) -> tuple[str, str, str]:
    pages = f"processed/pages/{DOCUMENT_ID}/{manifest_sha}/v1/pages.jsonl"
    version = f"manifests/extractions/{DOCUMENT_ID}/{manifest_sha}/v1.json"
    latest = f"manifests/extractions/{DOCUMENT_ID}/latest.json"
    return pages, version, latest


def test_extracts_publishes_in_order_and_second_run_is_unchanged(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["texto", None, "final"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    service = ExtractionService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
        now=lambda: datetime(2026, 8, 1, 12, tzinfo=UTC),
    )

    first = asyncio.run(service.run([download]))
    upload_count = len(storage.uploads)
    second = asyncio.run(service.run([download]))
    pages_key, version_key, latest_key = _keys(download.sha256)

    assert first.extracted_count == 1
    assert first.empty_pages == 1
    assert [key for key, _overwrite in storage.uploads[:3]] == [
        pages_key,
        version_key,
        latest_key,
    ]
    assert storage.uploads[0][1] is False
    assert storage.uploads[1][1] is False
    assert storage.uploads[2][1] is True
    assert second.unchanged_count == 1
    assert len(storage.uploads) == upload_count


def test_resume_skips_every_page_already_registered(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a", "b", "c"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    settings = _settings(tmp_path)
    version_dir = settings.extraction_cache_directory / DOCUMENT_ID / download.sha256 / "v1"
    pages_path = version_dir / "pages.jsonl"
    first_page = ExtractedPage(
        document_id=DOCUMENT_ID,
        document_sha256=download.sha256,
        pdf_page_index=0,
        page_number=1,
        text="Já concluída",
        character_count=len("Já concluída"),
        extraction_status="ok",
    )
    append_page(pages_path, first_page)
    instant = datetime(2026, 8, 1, 12, tzinfo=UTC)
    write_checkpoint(
        version_dir / "checkpoint.json",
        ExtractionCheckpoint(
            document_id=DOCUMENT_ID,
            document_sha256=download.sha256,
            total_pages=3,
            next_page_index=1,
            successful_pages=1,
            started_at=instant,
            updated_at=instant,
        ),
    )
    extractor = FakeExtractor(3)
    service = ExtractionService(
        settings=settings,
        storage=storage,
        logger=configure_logging("CRITICAL"),
        extractor=extractor,
        now=lambda: instant,
    )

    result = asyncio.run(service.run([download]))

    assert result.resumed_count == 1
    assert result.resumed_pages == 1
    assert extractor.calls == [1, 2]


def test_page_failure_is_recorded_and_does_not_stop_document(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a", "b", "c"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    extractor = FakeExtractor(3, fail_at={1})
    result = asyncio.run(
        ExtractionService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            extractor=extractor,
        ).run([download])
    )

    assert result.failed_count == 0
    assert result.failed_pages == 1
    assert result.manifests[0].status == "completed_with_errors"
    assert extractor.calls == [0, 1, 2]


def test_force_reuses_remote_manifest_despite_new_timestamps(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a", "b"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    first_time = datetime(2026, 8, 1, 12, tzinfo=UTC)
    first = asyncio.run(
        ExtractionService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            now=lambda: first_time,
        ).run([download])
    )
    canonical = first.manifests[0]
    version_key = _keys(download.sha256)[1]
    version_uploads = sum(key == version_key for key, _overwrite in storage.uploads)
    version_dir = (
        _settings(tmp_path).extraction_cache_directory / DOCUMENT_ID / download.sha256 / "v1"
    )
    stale_intermediates = [
        version_dir / ".extraction-manifest.json",
        version_dir / ".extraction-latest.json",
        version_dir / ".pages.jsonl.dead.tmp",
    ]
    for path in stale_intermediates:
        path.write_text("stale", encoding="utf-8")

    second = asyncio.run(
        ExtractionService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            now=lambda: first_time + timedelta(days=1),
        ).run([download], force=True)
    )

    assert second.failed_count == 0
    assert second.manifests[0].started_at == canonical.started_at
    assert second.manifests[0].completed_at == canonical.completed_at
    assert sum(key == version_key for key, _overwrite in storage.uploads) == version_uploads
    assert storage.download_count == 1
    assert all(not path.exists() for path in stale_intermediates)


def test_missing_latest_is_repaired_without_reextracting(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a", "b"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    extractor = FakeExtractor(2)
    service = ExtractionService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
        extractor=extractor,
    )
    first = asyncio.run(service.run([download]))
    latest_key = _keys(download.sha256)[2]
    del storage.objects[latest_key]
    del storage.content_types[latest_key]
    del storage.sha256s[latest_key]
    calls_before_retry = list(extractor.calls)

    second = asyncio.run(service.run([download]))

    assert first.failed_count == 0
    assert second.unchanged_count == 1
    assert extractor.calls == calls_before_retry
    assert storage.objects[latest_key]


@pytest.mark.parametrize("invalid_payload", [b"{", b"[]"])
def test_force_rejects_invalid_remote_manifest(
    tmp_path: Path,
    invalid_payload: bytes,
) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    version_key = _keys(download.sha256)[1]
    storage.objects[version_key] = invalid_payload
    storage.content_types[version_key] = "application/json"
    storage.sha256s[version_key] = "a" * 64

    result = asyncio.run(
        ExtractionService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
        ).run([download], force=True)
    )

    assert result.failed_count == 1


def test_force_rejects_deterministic_manifest_divergence(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a", "b"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    service = ExtractionService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([download]))
    divergent = first.manifests[0].model_copy(update={"successful_pages": 1, "empty_pages": 1})
    version_key = _keys(download.sha256)[1]
    storage.objects[version_key] = divergent.model_dump_json().encode()

    second = asyncio.run(service.run([download], force=True))

    assert second.failed_count == 1


def test_force_rejects_divergent_remote_pages(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    service = ExtractionService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    first = asyncio.run(service.run([download]))
    pages_key = _keys(download.sha256)[0]
    storage.objects[pages_key] = b'{"divergent":true}\n'

    second = asyncio.run(service.run([download], force=True))

    assert first.failed_count == 0
    assert second.failed_count == 1


def test_new_extraction_version_uses_new_artifacts_and_same_pdf_cache(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    settings = _settings(tmp_path)
    first = asyncio.run(
        ExtractionService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            extraction_version="v1",
        ).run([download])
    )
    second = asyncio.run(
        ExtractionService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            extraction_version="v2",
        ).run([download])
    )

    assert first.extracted_count == second.extracted_count == 1
    assert storage.download_count == 1
    assert any("/v1/pages.jsonl" in key for key in storage.objects)
    assert any("/v2/pages.jsonl" in key for key in storage.objects)
    assert any(key.endswith("/v1.json") for key in storage.objects)
    assert any(key.endswith("/v2.json") for key in storage.objects)


def test_corrupted_pdf_fails_document_without_publishing(tmp_path: Path) -> None:
    payload = b"%PDF-this-is-not-a-complete-document"
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)

    result = asyncio.run(
        ExtractionService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
        ).run([download])
    )

    assert result.failed_count == 1
    assert result.manifests == ()
    assert storage.uploads == []


def test_cancellation_preserves_only_pages_written_before_it(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "document.pdf", ["a", "b", "c"])
    download = download_manifest(payload)
    storage = MemoryArtifactStorage(download, payload)
    extractor = FakeExtractor(3, cancel_at=1)
    service = ExtractionService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=logging.getLogger("cancel-test"),
        extractor=extractor,
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(service.run([download]))

    version_dir = (
        _settings(tmp_path).extraction_cache_directory / DOCUMENT_ID / download.sha256 / "v1"
    )
    assert len((version_dir / "pages.jsonl").read_text().splitlines()) == 1
    checkpoint = json.loads((version_dir / "checkpoint.json").read_text())
    assert checkpoint["next_page_index"] == 1
    assert storage.uploads == []
