"""Extração conservadora de uma página por vez com PyMuPDF."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Protocol

import pymupdf

from fauna_rag_scraper.extraction.models import ExtractedPage

_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_BLANK_LINES = re.compile(r"\n{4,}")


class PdfExtractionError(RuntimeError):
    """O PDF inteiro não pode ser processado com segurança."""


class OpenPdf(Protocol):
    @property
    def page_count(self) -> int: ...

    def extract_page(
        self,
        index: int,
        *,
        document_id: str,
        document_sha256: str,
        extraction_version: str,
    ) -> ExtractedPage: ...

    def close(self) -> None: ...


class PdfExtractor(Protocol):
    def open(self, path: Path) -> OpenPdf: ...


class PyMuPdfDocument:
    def __init__(self, path: Path) -> None:
        try:
            self._document: Any = pymupdf.open(path)
        except Exception as error:
            raise PdfExtractionError("PyMuPDF não conseguiu abrir o PDF") from error
        if not bool(self._document.is_pdf):
            self._document.close()
            raise PdfExtractionError("arquivo local não foi reconhecido como PDF")
        if bool(self._document.needs_pass):
            self._document.close()
            raise PdfExtractionError("PDF protegido por senha não é suportado")
        if int(self._document.page_count) <= 0:
            self._document.close()
            raise PdfExtractionError("PDF não possui páginas")

    @property
    def page_count(self) -> int:
        return int(self._document.page_count)

    def extract_page(
        self,
        index: int,
        *,
        document_id: str,
        document_sha256: str,
        extraction_version: str,
    ) -> ExtractedPage:
        page = self._document.load_page(index)
        blocks = page.get_text("blocks", sort=True)
        text_blocks = [
            str(block[4])
            for block in blocks
            if len(block) >= 7 and int(block[6]) == 0 and str(block[4]).strip()
        ]
        text = normalize_text("\n\n".join(text_blocks))
        raw_label = str(page.get_label() or "").strip()
        label = raw_label if 0 < len(raw_label) <= 64 else None
        status = "ok" if text else "possible_scanned_page"
        return ExtractedPage(
            document_id=document_id,
            document_sha256=document_sha256,
            pdf_page_index=index,
            page_number=index + 1,
            printed_page_label=label,
            text=text,
            character_count=len(text),
            extraction_status=status,
            extraction_version=extraction_version,
        )

    def close(self) -> None:
        self._document.close()


class PdfPageExtractor:
    def open(self, path: Path) -> OpenPdf:
        return PyMuPdfDocument(path)


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))
    cleaned = "".join(
        character
        for character in normalized
        if character in {"\n", "\t"} or unicodedata.category(character) not in {"Cc", "Cs"}
    )
    cleaned = _TRAILING_SPACE.sub("", cleaned)
    cleaned = _EXCESS_BLANK_LINES.sub("\n\n\n", cleaned)
    return cleaned.strip()
