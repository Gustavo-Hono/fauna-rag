from __future__ import annotations

from pathlib import Path

from fauna_rag_scraper.extraction.extractor import PdfPageExtractor, normalize_text
from fauna_rag_scraper.extraction.models import EXTRACTION_VERSION
from pdf_fixtures import DOCUMENT_ID, create_pdf, download_manifest


def test_extracts_pages_with_physical_indices_and_pdf_label(tmp_path: Path) -> None:
    path = tmp_path / "labeled.pdf"
    payload = create_pdf(
        path,
        ["Primeira página", "Segunda página"],
        labels=[{"startpage": 0, "prefix": "A-", "style": "D", "firstpagenum": 298}],
    )
    manifest = download_manifest(payload)
    document = PdfPageExtractor().open(path)
    try:
        first = document.extract_page(
            0,
            document_id=DOCUMENT_ID,
            document_sha256=manifest.sha256,
            extraction_version=EXTRACTION_VERSION,
        )
        second = document.extract_page(
            1,
            document_id=DOCUMENT_ID,
            document_sha256=manifest.sha256,
            extraction_version=EXTRACTION_VERSION,
        )
    finally:
        document.close()

    assert first.pdf_page_index == 0
    assert first.page_number == 1
    assert first.printed_page_label == "A-298"
    assert first.text == "Primeira página"
    assert second.pdf_page_index == 1
    assert second.page_number == 2
    assert second.printed_page_label == "A-299"


def test_page_without_text_is_marked_as_possible_scan(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    payload = create_pdf(path, [None])
    manifest = download_manifest(payload)
    document = PdfPageExtractor().open(path)
    try:
        page = document.extract_page(
            0,
            document_id=DOCUMENT_ID,
            document_sha256=manifest.sha256,
            extraction_version=EXTRACTION_VERSION,
        )
    finally:
        document.close()

    assert page.extraction_status == "possible_scanned_page"
    assert page.text == ""
    assert page.character_count == 0
    assert page.printed_page_label is None


def test_normalization_is_conservative() -> None:
    raw = "  Onça\r\ncom hífen-\r\n\r\n\r\n\r\nAmeaça\x00   \n"
    assert normalize_text(raw) == "Onça\ncom hífen-\n\n\nAmeaça"
