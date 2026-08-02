from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest

from fauna_rag_scraper.extraction.io import (
    ExtractionStateError,
    PageProgress,
    append_page,
    inspect_pages,
    load_checkpoint,
    reconcile_checkpoint,
    repair_partial_last_line,
)
from fauna_rag_scraper.extraction.models import ExtractedPage, ExtractionCheckpoint
from pdf_fixtures import DOCUMENT_ID

SHA256 = "a" * 64
NOW = datetime(2026, 8, 1, tzinfo=UTC)


def _page(
    index: int,
    status: Literal["ok", "possible_scanned_page", "failed"] = "ok",
) -> ExtractedPage:
    text = f"página {index}" if status == "ok" else ""
    return ExtractedPage(
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        pdf_page_index=index,
        page_number=index + 1,
        text=text,
        character_count=len(text),
        extraction_status=status,
        error_code="RuntimeError" if status == "failed" else None,
    )


def test_repairs_only_partial_last_line_and_preserves_complete_pages(tmp_path: Path) -> None:
    path = tmp_path / "pages.jsonl"
    append_page(path, _page(0))
    with path.open("ab") as output:
        output.write(b'{"document_id":')

    assert repair_partial_last_line(path)
    progress = inspect_pages(
        path,
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        total_pages=2,
    )
    assert progress.count == 1
    assert path.read_bytes().endswith(b"\n")


def test_reconciles_jsonl_ahead_of_checkpoint_without_reprocessing(tmp_path: Path) -> None:
    path = tmp_path / "pages.jsonl"
    append_page(path, _page(0))
    append_page(path, _page(1, "possible_scanned_page"))
    progress = inspect_pages(
        path,
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        total_pages=3,
    )
    checkpoint = ExtractionCheckpoint(
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        total_pages=3,
        next_page_index=1,
        successful_pages=1,
        started_at=NOW,
        updated_at=NOW,
    )

    reconciled = reconcile_checkpoint(
        checkpoint=checkpoint,
        progress=progress,
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        total_pages=3,
        now=NOW,
    )

    assert reconciled.next_page_index == 2
    assert reconciled.successful_pages == 1
    assert reconciled.empty_pages == 1


def test_rejects_checkpoint_ahead_of_jsonl() -> None:
    checkpoint = ExtractionCheckpoint(
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        total_pages=3,
        next_page_index=1,
        successful_pages=1,
        started_at=NOW,
        updated_at=NOW,
    )
    with pytest.raises(ExtractionStateError, match="à frente"):
        reconcile_checkpoint(
            checkpoint=checkpoint,
            progress=PageProgress(0, 0, 0, 0),
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            total_pages=3,
            now=NOW,
        )


def test_rejects_checkpoint_from_another_document_hash() -> None:
    checkpoint = ExtractionCheckpoint(
        document_id=DOCUMENT_ID,
        document_sha256="b" * 64,
        total_pages=3,
        next_page_index=0,
        started_at=NOW,
        updated_at=NOW,
    )

    with pytest.raises(ExtractionStateError, match="outro PDF"):
        reconcile_checkpoint(
            checkpoint=checkpoint,
            progress=PageProgress(0, 0, 0, 0),
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            total_pages=3,
            now=NOW,
        )


def test_rejects_corrupted_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.json"
    path.write_text('{"document_id":', encoding="utf-8")

    with pytest.raises(ExtractionStateError, match="inválido"):
        load_checkpoint(path)
