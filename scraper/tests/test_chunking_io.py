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
    read_chunking_manifests,
    reconcile_checkpoint,
    repair_partial_last_line,
    truncate_chunks,
)
from fauna_rag_scraper.chunking.models import ChunkingCheckpoint, TextChunk
from fauna_rag_scraper.downloading.io import InputDataError
from fauna_rag_scraper.extraction.models import ExtractedPage
from pdf_fixtures import (
    DOCUMENT_ID,
    chunking_manifest,
    download_manifest,
    extraction_manifest,
    text_chunk,
)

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


def test_reconcile_rejects_orphan_chunks_without_checkpoint() -> None:
    with pytest.raises(ChunkingStateError, match="sem checkpoint"):
        reconcile_checkpoint(
            checkpoint=None,
            chunk_count=1,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            pages_sha256=PAGES_SHA256,
            total_pages=1,
            now=NOW,
        )


@pytest.mark.parametrize(
    ("chunks", "message"),
    [
        ([_chunk(0), _chunk(2)], "lacuna"),
        ([_chunk(0, page_index=1), _chunk(1, page_index=0)], "ordem de páginas"),
        ([_chunk(0).model_copy(update={"document_sha256": "c" * 64})], "outra execução"),
        ([_chunk(0).model_copy(update={"chunking_version": "v2"})], "outra execução"),
    ],
)
def test_inspect_rejects_gap_page_regression_and_foreign_identity(
    tmp_path: Path,
    chunks: list[TextChunk],
    message: str,
) -> None:
    path = tmp_path / "chunks.jsonl"
    append_chunks(path, chunks)

    with pytest.raises(ChunkingStateError, match=message):
        inspect_chunks(
            path,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
        )


@pytest.mark.parametrize("payload", [b"\n", b"\xff\n", b"{}\n"])
def test_inspect_rejects_empty_non_utf8_and_invalid_lines(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "chunks.jsonl"
    path.write_bytes(payload)

    with pytest.raises(ChunkingStateError):
        inspect_chunks(
            path,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
        )


def test_truncate_rejects_missing_confirmed_lines_without_replacing_source(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    append_chunks(path, [_chunk(0)])
    original = path.read_bytes()

    with pytest.raises(ChunkingStateError, match="menos linhas"):
        truncate_chunks(path, 2)
    with pytest.raises(ValueError, match="inválido"):
        truncate_chunks(path, -1)

    assert path.read_bytes() == original
    assert list(tmp_path.glob(".*.tmp")) == []


def test_chunking_snapshot_accepts_exact_duplicate_and_rejects_conflict(tmp_path: Path) -> None:
    download = download_manifest(b"%PDF-snapshot")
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
    manifest = chunking_manifest(extraction, [text_chunk(download.sha256, 0, "texto")])
    path = tmp_path / "documents-chunked.jsonl"
    path.write_text(
        f"{manifest.model_dump_json()}\n\n{manifest.model_dump_json()}\n",
        encoding="utf-8",
    )

    assert read_chunking_manifests(path) == [manifest]

    conflicting = manifest.model_copy(update={"chunks_sha256": "f" * 64})
    path.write_text(
        f"{manifest.model_dump_json()}\n{conflicting.model_dump_json()}\n",
        encoding="utf-8",
    )
    with pytest.raises(InputDataError, match="conflitante"):
        read_chunking_manifests(path)
