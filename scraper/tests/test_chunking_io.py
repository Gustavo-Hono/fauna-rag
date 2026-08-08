from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fauna_rag_scraper.chunking.io import (
    ChunkingStateError,
    append_chunks,
    inspect_chunks,
    load_checkpoint,
    reconcile_checkpoint,
    repair_partial_last_line,
    truncate_chunks,
)
from fauna_rag_scraper.chunking.models import ChunkingCheckpoint, TextChunk
from pdf_fixtures import DOCUMENT_ID

SHA256 = "a" * 64
PAGES_SHA256 = "b" * 64
NOW = datetime(2026, 8, 2, tzinfo=UTC)


def _chunk(index: int, *, page_index: int = 0) -> TextChunk:
    text = f"chunk {index}"
    return TextChunk(
        chunk_id=f"{DOCUMENT_ID}-aaaaaaaaaaaa-p{page_index + 1:04d}-c{index:03d}",
        chunk_index=index,
        page_chunk_index=index,
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        title="Documento",
        pdf_page_index_start=page_index,
        pdf_page_index_end=page_index,
        page_start=page_index + 1,
        page_end=page_index + 1,
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        character_count=len(text),
        estimated_token_count=2,
        source_url="https://example.invalid/document.pdf",
        extraction_version="v1",
    )


def test_repairs_partial_line_and_truncates_unconfirmed_chunks(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    append_chunks(path, [_chunk(0), _chunk(1)])
    with path.open("ab") as output:
        output.write(b'{"chunk_id":')

    assert repair_partial_last_line(path)
    assert (
        inspect_chunks(
            path,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
        )
        == 2
    )

    truncate_chunks(path, 1)

    assert len(path.read_text().splitlines()) == 1


def test_reconcile_accepts_jsonl_ahead_but_rejects_checkpoint_ahead() -> None:
    checkpoint = ChunkingCheckpoint(
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        pages_sha256=PAGES_SHA256,
        total_pages=2,
        next_page_index=1,
        chunked_pages=1,
        chunk_count=1,
        started_at=NOW,
        updated_at=NOW,
    )

    reconciled = reconcile_checkpoint(
        checkpoint=checkpoint,
        chunk_count=2,
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        chunking_version="v1",
        pages_sha256=PAGES_SHA256,
        total_pages=2,
        now=NOW,
    )

    assert reconciled.chunk_count == 1
    with pytest.raises(ChunkingStateError, match="à frente"):
        reconcile_checkpoint(
            checkpoint=checkpoint,
            chunk_count=0,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            pages_sha256=PAGES_SHA256,
            total_pages=2,
            now=NOW,
        )


def test_rejects_checkpoint_from_another_pages_hash_and_corruption(tmp_path: Path) -> None:
    checkpoint = ChunkingCheckpoint(
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        pages_sha256="c" * 64,
        total_pages=1,
        next_page_index=0,
        started_at=NOW,
        updated_at=NOW,
    )
    with pytest.raises(ChunkingStateError, match="outra entrada"):
        reconcile_checkpoint(
            checkpoint=checkpoint,
            chunk_count=0,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            pages_sha256=PAGES_SHA256,
            total_pages=1,
            now=NOW,
        )

    path = tmp_path / "checkpoint.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ChunkingStateError, match="inválido"):
        load_checkpoint(path)
