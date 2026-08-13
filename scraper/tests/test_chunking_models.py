from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from fauna_rag_scraper.chunking.models import ChunkingCheckpoint, ChunkingManifest, TextChunk
from fauna_rag_scraper.extraction.models import ExtractedPage
from pdf_fixtures import (
    DOCUMENT_ID,
    chunking_manifest,
    download_manifest,
    extraction_manifest,
    text_chunk,
)

NOW = datetime(2026, 8, 12, tzinfo=UTC)


def _text_chunk_data() -> dict[str, object]:
    return text_chunk("a" * 64, 0, "Panthera onca").model_dump()


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"pdf_page_index_end": 1}, "páginas físicas"),
        ({"page_end": 2}, "atravessam páginas"),
        ({"page_start": 2, "page_end": 2}, "índice físico"),
        ({"character_count": 999}, "character_count"),
        ({"common_names": ("onça", "onça")}, "duplicatas"),
        ({"scientific_names": ("Panthera onca", "Panthera onca")}, "duplicatas"),
    ],
)
def test_text_chunk_rejects_broken_citation_invariants(
    updates: dict[str, object],
    message: str,
) -> None:
    data = _text_chunk_data()
    data.update(updates)

    with pytest.raises(ValidationError, match=message):
        TextChunk.model_validate(data)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"chunked_pages": 1, "next_page_index": 0}, "contadores"),
        ({"next_page_index": 3, "chunked_pages": 3}, "ultrapassa"),
        ({"status": "completed", "next_page_index": 1, "chunked_pages": 1}, "completo"),
    ],
)
def test_checkpoint_rejects_inconsistent_progress(
    updates: dict[str, object],
    message: str,
) -> None:
    data: dict[str, object] = {
        "document_id": DOCUMENT_ID,
        "document_sha256": "a" * 64,
        "extraction_version": "v1",
        "pages_sha256": "b" * 64,
        "total_pages": 2,
        "next_page_index": 0,
        "started_at": NOW,
        "updated_at": NOW,
    }
    data.update(updates)

    with pytest.raises(ValidationError, match=message):
        ChunkingCheckpoint.model_validate(data)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"chunked_pages": 0, "skipped_pages": 0}, "não cobrem"),
        ({"status": "completed_with_skipped_pages"}, "status"),
        ({"target_tokens": 901, "max_tokens": 900}, "excede"),
        ({"overlap_tokens": 800}, "menor"),
    ],
)
def test_manifest_rejects_inconsistent_counts_status_and_limits(
    updates: dict[str, object],
    message: str,
) -> None:
    download = download_manifest(b"%PDF-model")
    page = ExtractedPage(
        document_id=download.document_id,
        document_sha256=download.sha256,
        pdf_page_index=0,
        page_number=1,
        text="texto",
        character_count=5,
        extraction_status="ok",
    )
    extraction = extraction_manifest(download, [page])
    chunk = text_chunk(download.sha256, 0, "texto")
    data = chunking_manifest(extraction, [chunk]).model_dump()
    data.update(updates)

    with pytest.raises(ValidationError, match=message):
        ChunkingManifest.model_validate(data)
