from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from fauna_rag_scraper.chunking.cache import (
    ChunkingInputCache,
    PagesCacheError,
    validate_pages,
)
from fauna_rag_scraper.extraction.models import ExtractedPage
from fauna_rag_scraper.logging import configure_logging
from fauna_rag_scraper.storage.base import StoredArtifact
from pdf_fixtures import (
    DOCUMENT_ID,
    MemoryArtifactStorage,
    download_manifest,
    extracted_pages_payload,
    extraction_manifest,
)


def _page(sha256: str) -> ExtractedPage:
    return ExtractedPage(
        document_id=DOCUMENT_ID,
        document_sha256=sha256,
        pdf_page_index=0,
        page_number=1,
        text="Panthera onca",
        character_count=len("Panthera onca"),
        extraction_status="ok",
    )


class InterruptedArtifactStorage(MemoryArtifactStorage):
    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        del key
        destination.write_bytes(b"partial")
        raise OSError("download interrompido")


def test_downloads_validates_and_reuses_pages_cache(tmp_path: Path) -> None:
    download = download_manifest(b"%PDF-test")
    pages = [_page(download.sha256)]
    payload = extracted_pages_payload(pages)
    manifest = extraction_manifest(download, pages)
    key = f"processed/pages/{DOCUMENT_ID}/{download.sha256}/v1/pages.jsonl"
    storage = MemoryArtifactStorage(download, b"%PDF-test")
    storage.seed_artifact(key, payload)
    cache = ChunkingInputCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    first, first_hit = asyncio.run(cache.materialize(manifest, key=key))
    second, second_hit = asyncio.run(cache.materialize(manifest, key=key))

    assert first == second
    assert not first_hit
    assert second_hit
    assert first.read_bytes() == payload
    assert list(first.parent.glob("*.part.*")) == []


def test_invalid_local_cache_is_replaced_and_partial_download_is_removed(
    tmp_path: Path,
) -> None:
    download = download_manifest(b"%PDF-test")
    pages = [_page(download.sha256)]
    payload = extracted_pages_payload(pages)
    manifest = extraction_manifest(download, pages)
    key = f"processed/pages/{DOCUMENT_ID}/{download.sha256}/v1/pages.jsonl"
    storage = MemoryArtifactStorage(download, b"%PDF-test")
    storage.seed_artifact(key, payload)
    cache = ChunkingInputCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    destination = cache.pages_path(manifest)
    destination.parent.mkdir(parents=True)
    destination.write_text("corrompido", encoding="utf-8")

    materialized, hit = asyncio.run(cache.materialize(manifest, key=key))

    assert not hit
    assert materialized.read_bytes() == payload
    with pytest.raises(PagesCacheError):
        validate_pages(tmp_path / "missing.jsonl", manifest)

    interrupted = InterruptedArtifactStorage(download, b"%PDF-test")
    interrupted_cache = ChunkingInputCache(
        root=tmp_path / "interrupted",
        storage=interrupted,
        logger=configure_logging("CRITICAL"),
    )
    with pytest.raises(OSError, match="interrompido"):
        asyncio.run(interrupted_cache.materialize(manifest, key=key))
    interrupted_destination = interrupted_cache.pages_path(manifest)
    assert not interrupted_destination.exists()
    assert list(interrupted_destination.parent.glob("*.part.*")) == []
