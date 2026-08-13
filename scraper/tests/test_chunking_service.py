from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import fauna_rag_scraper.chunking.service as chunking_service_module
from fauna_rag_scraper.chunking.chunker import ChunkDraft, ChunkingConfig
from fauna_rag_scraper.chunking.service import ChunkingService
from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.extraction.models import ExtractedPage, ExtractionManifest
from fauna_rag_scraper.logging import configure_logging
from pdf_fixtures import (
    DOCUMENT_ID,
    MemoryArtifactStorage,
    download_manifest,
    extracted_pages_payload,
    extraction_manifest,
)


def _settings(tmp_path: Path) -> ScraperSettings:
    return ScraperSettings.model_construct(
        log_level="CRITICAL",
        storage_processed_prefix="processed",
        storage_chunking_manifest_prefix="manifests/chunking",
        chunking_cache_directory=tmp_path / "chunking-cache",
        chunk_target_tokens=8,
        chunk_max_tokens=10,
        chunk_overlap_tokens=2,
    )


def _page(
    sha256: str,
    index: int,
    text: str | None,
    *,
    failed: bool = False,
) -> ExtractedPage:
    status = "failed" if failed else ("ok" if text else "possible_scanned_page")
    value = "" if failed else (text or "")
    return ExtractedPage(
        document_id=DOCUMENT_ID,
        document_sha256=sha256,
        pdf_page_index=index,
        page_number=index + 1,
        text=value,
        character_count=len(value),
        extraction_status=status,
        error_code="RuntimeError" if failed else None,
    )


def _seed(
    tmp_path: Path,
    texts: list[str | None],
    *,
    failed_at: set[int] | None = None,
) -> tuple[ExtractionManifest, MemoryArtifactStorage]:
    del tmp_path
    download = download_manifest(b"%PDF-test")
    pages = [
        _page(download.sha256, index, text, failed=index in (failed_at or set()))
        for index, text in enumerate(texts)
    ]
    manifest = extraction_manifest(download, pages)
    storage = MemoryArtifactStorage(download, b"%PDF-test")
    storage.seed_artifact(_pages_key(download.sha256), extracted_pages_payload(pages))
    return manifest, storage


def _pages_key(sha256: str) -> str:
    return f"processed/pages/{DOCUMENT_ID}/{sha256}/v1/pages.jsonl"


def _keys(sha256: str, version: str = "v1") -> tuple[str, str, str]:
    chunks = f"processed/chunks/{DOCUMENT_ID}/{sha256}/v1/{version}/chunks.jsonl"
    manifest = f"manifests/chunking/{DOCUMENT_ID}/{sha256}/v1/{version}.json"
    latest = f"manifests/chunking/{DOCUMENT_ID}/latest.json"
    return chunks, manifest, latest


class RecordingChunker:
    config = ChunkingConfig(target_tokens=8, max_tokens=10, overlap_tokens=2)

    def __init__(self, cancel_text: str | None = None) -> None:
        self.cancel_text = cancel_text
        self.calls: list[str] = []

    def split(self, text: str) -> tuple[ChunkDraft, ...]:
        self.calls.append(text)
        if text == self.cancel_text:
            raise asyncio.CancelledError
        return (ChunkDraft(text, 2, (), (), None),)


class EmptyChunker(RecordingChunker):
    def split(self, text: str) -> tuple[ChunkDraft, ...]:
        self.calls.append(text)
        return ()


class OversizedChunker(RecordingChunker):
    def split(self, text: str) -> tuple[ChunkDraft, ...]:
        self.calls.append(text)
        return (ChunkDraft(text, self.config.max_tokens + 1, (), (), None),)


def test_chunks_publishes_in_order_skips_empty_pages_and_is_unchanged(
    tmp_path: Path,
) -> None:
    text = " ".join(f"termo{index}" for index in range(24))
    extraction, storage = _seed(
        tmp_path,
        [text, None, "Panthera onca ameaçada", "conteúdo que falhou"],
        failed_at={3},
    )
    service = ChunkingService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    first = asyncio.run(service.run([extraction]))
    uploads_after_first = len(storage.uploads)
    second = asyncio.run(service.run([extraction]))
    chunks_key, version_key, latest_key = _keys(extraction.document_sha256)

    assert first.chunked_count == 1
    assert first.chunked_pages == 2
    assert first.skipped_pages == 2
    assert first.chunk_count >= 4
    assert [key for key, _overwrite in storage.uploads[:3]] == [
        chunks_key,
        version_key,
        latest_key,
    ]
    assert [overwrite for _key, overwrite in storage.uploads[:3]] == [False, False, True]
    assert second.unchanged_count == 1
    assert len(storage.uploads) == uploads_after_first
    chunks = [json.loads(line) for line in storage.objects[chunks_key].splitlines()]
    assert all(chunk["page_start"] == chunk["page_end"] for chunk in chunks)
    assert any(chunk["scientific_names"] == ["Panthera onca"] for chunk in chunks)
    assert all(chunk["page_start"] != 4 for chunk in chunks)


def test_resume_does_not_rechunk_confirmed_pages(tmp_path: Path) -> None:
    extraction, storage = _seed(tmp_path, ["página 0", "página 1", "página 2"])
    cancelling = RecordingChunker(cancel_text="página 1")
    settings = _settings(tmp_path)
    service = ChunkingService(
        settings=settings,
        storage=storage,
        logger=configure_logging("CRITICAL"),
        chunker=cancelling,
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(service.run([extraction]))

    resumed_chunker = RecordingChunker()
    result = asyncio.run(
        ChunkingService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=resumed_chunker,
        ).run([extraction])
    )

    assert result.resumed_count == 1
    assert result.resumed_pages == 1
    assert cancelling.calls == ["página 0", "página 1"]
    assert resumed_chunker.calls == ["página 1", "página 2"]
    assert result.chunk_count == 3


def test_resume_discards_chunks_written_before_unconfirmed_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, storage = _seed(tmp_path, ["página 0", "página 1"])
    settings = _settings(tmp_path)
    original_write = chunking_service_module.write_checkpoint
    calls = 0

    def interrupt_after_append(path: Path, checkpoint: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise asyncio.CancelledError
        original_write(path, checkpoint)  # type: ignore[arg-type]

    monkeypatch.setattr(chunking_service_module, "write_checkpoint", interrupt_after_append)
    first_chunker = RecordingChunker()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            ChunkingService(
                settings=settings,
                storage=storage,
                logger=configure_logging("CRITICAL"),
                chunker=first_chunker,
            ).run([extraction])
        )

    monkeypatch.setattr(chunking_service_module, "write_checkpoint", original_write)
    resumed_chunker = RecordingChunker()
    result = asyncio.run(
        ChunkingService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=resumed_chunker,
        ).run([extraction])
    )

    assert first_chunker.calls == ["página 0"]
    assert resumed_chunker.calls == ["página 0", "página 1"]
    assert result.resumed_pages == 0
    assert result.chunk_count == 2


def test_force_reuses_remote_manifest_despite_new_timestamps(tmp_path: Path) -> None:
    extraction, storage = _seed(tmp_path, ["página única"])
    first_time = datetime(2026, 8, 2, 12, tzinfo=UTC)
    first = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=RecordingChunker(),
            now=lambda: first_time,
        ).run([extraction])
    )
    canonical = first.manifests[0]
    version_key = _keys(extraction.document_sha256)[1]
    version_uploads = sum(key == version_key for key, _overwrite in storage.uploads)

    second = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=RecordingChunker(),
            now=lambda: first_time + timedelta(days=1),
        ).run([extraction], force=True)
    )

    assert second.failed_count == 0
    assert second.manifests[0] == canonical
    assert sum(key == version_key for key, _overwrite in storage.uploads) == version_uploads
    assert storage.artifact_download_count == 1


@pytest.mark.parametrize("invalid_payload", [b"{", b"[]"])
def test_force_rejects_invalid_remote_manifest(
    tmp_path: Path,
    invalid_payload: bytes,
) -> None:
    extraction, storage = _seed(tmp_path, ["texto"])
    version_key = _keys(extraction.document_sha256)[1]
    storage.seed_artifact(version_key, invalid_payload, content_type="application/json")

    result = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=RecordingChunker(),
        ).run([extraction], force=True)
    )

    assert result.failed_count == 1


def test_force_rejects_deterministic_manifest_divergence(tmp_path: Path) -> None:
    extraction, storage = _seed(tmp_path, ["texto"])
    service = ChunkingService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
        chunker=RecordingChunker(),
    )
    first = asyncio.run(service.run([extraction]))
    divergent = first.manifests[0].model_copy(update={"chunks_sha256": "c" * 64})
    version_key = _keys(extraction.document_sha256)[1]
    storage.objects[version_key] = divergent.model_dump_json().encode()

    second = asyncio.run(service.run([extraction], force=True))

    assert second.failed_count == 1


def test_new_chunking_version_uses_new_artifacts_and_same_pages_cache(
    tmp_path: Path,
) -> None:
    extraction, storage = _seed(tmp_path, ["texto"])
    settings = _settings(tmp_path)
    first = asyncio.run(
        ChunkingService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=RecordingChunker(),
            chunking_version="v1",
        ).run([extraction])
    )
    second = asyncio.run(
        ChunkingService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=RecordingChunker(),
            chunking_version="v2",
        ).run([extraction])
    )

    assert first.chunked_count == second.chunked_count == 1
    assert storage.artifact_download_count == 1
    assert _keys(extraction.document_sha256, "v1")[0] in storage.objects
    assert _keys(extraction.document_sha256, "v2")[0] in storage.objects


def test_document_without_any_text_fails_without_publishing(tmp_path: Path) -> None:
    extraction, storage = _seed(tmp_path, [None, None])

    result = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
        ).run([extraction])
    )

    assert result.failed_count == 1
    assert result.manifests == ()
    assert storage.uploads == []


@pytest.mark.parametrize("chunker", [EmptyChunker(), OversizedChunker()])
def test_rejects_text_page_that_produces_no_valid_chunk(
    tmp_path: Path,
    chunker: RecordingChunker,
) -> None:
    extraction, storage = _seed(tmp_path, ["texto útil"])

    result = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=chunker,
        ).run([extraction])
    )

    assert result.failed_count == 1
    assert result.manifests == ()
    assert storage.uploads == []


@pytest.mark.parametrize("mode", ["gap", "missing", "extra"])
def test_rejects_pages_jsonl_with_structural_count_errors(tmp_path: Path, mode: str) -> None:
    extraction, storage = _seed(tmp_path, ["página 0", "página 1"])
    pages = [
        _page(extraction.document_sha256, 0, "página 0"),
        _page(extraction.document_sha256, 1, "página 1"),
    ]
    if mode == "gap":
        pages[0] = _page(extraction.document_sha256, 1, "página fora da posição")
        pages = pages[:1]
    elif mode == "missing":
        pages = pages[:1]
    else:
        extraction = extraction.model_copy(
            update={
                "total_pages": 1,
                "successful_pages": 1,
            }
        )
    payload = extracted_pages_payload(pages)
    extraction = extraction.model_copy(
        update={
            "pages_sha256": hashlib.sha256(payload).hexdigest(),
            "pages_content_length": len(payload),
        }
    )
    storage.seed_artifact(_pages_key(extraction.document_sha256), payload)

    result = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
        ).run([extraction])
    )

    assert result.failed_count == 1
    assert storage.uploads == []


def test_unchanged_run_repairs_missing_latest_without_rechunking(tmp_path: Path) -> None:
    extraction, storage = _seed(tmp_path, ["texto"])
    first_chunker = RecordingChunker()
    first = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=first_chunker,
        ).run([extraction])
    )
    latest_key = _keys(extraction.document_sha256)[2]
    del storage.objects[latest_key]
    del storage.content_types[latest_key]
    del storage.sha256s[latest_key]
    second_chunker = RecordingChunker()

    second = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=second_chunker,
        ).run([extraction])
    )

    assert first.chunked_count == 1
    assert second.unchanged_count == 1
    assert second_chunker.calls == []
    assert storage.uploads[-1] == (latest_key, True)


def test_unchanged_run_rejects_corrupt_remote_chunks_without_rechunking(tmp_path: Path) -> None:
    extraction, storage = _seed(tmp_path, ["texto"])
    first = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=RecordingChunker(),
        ).run([extraction])
    )
    assert first.chunked_count == 1
    chunks_key = _keys(extraction.document_sha256)[0]
    storage.sha256s[chunks_key] = "f" * 64
    chunker = RecordingChunker()

    second = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=chunker,
        ).run([extraction])
    )

    assert second.failed_count == 1
    assert chunker.calls == []


def test_preserves_printed_page_label_and_global_chunk_order(tmp_path: Path) -> None:
    extraction, storage = _seed(tmp_path, ["primeira", "segunda"])
    pages = [
        _page(extraction.document_sha256, 0, "primeira").model_copy(
            update={"printed_page_label": "i"}
        ),
        _page(extraction.document_sha256, 1, "segunda").model_copy(
            update={"printed_page_label": "298"}
        ),
    ]
    payload = extracted_pages_payload(pages)
    extraction = extraction.model_copy(
        update={
            "pages_sha256": hashlib.sha256(payload).hexdigest(),
            "pages_content_length": len(payload),
        }
    )
    storage.seed_artifact(_pages_key(extraction.document_sha256), payload)

    result = asyncio.run(
        ChunkingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            chunker=RecordingChunker(),
        ).run([extraction])
    )
    chunks_key = _keys(extraction.document_sha256)[0]
    chunks = [json.loads(line) for line in storage.objects[chunks_key].splitlines()]

    assert result.failed_count == 0
    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1]
    assert [chunk["printed_page_label"] for chunk in chunks] == ["i", "298"]
    assert [chunk["page_start"] for chunk in chunks] == [1, 2]
