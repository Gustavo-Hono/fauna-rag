from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fauna_rag_scraper.jsonl import write_documents_atomic
from fauna_rag_scraper.models import DiscoveredDocument


def _document() -> DiscoveredDocument:
    return DiscoveredDocument(
        document_id="volume-ii-mamiferos-123",
        schema_version=1,
        title="Volume II — Mamíferos",
        source_id="icmbio-livro-vermelho",
        publisher="ICMBio",
        source_page_url="https://www.gov.br/icmbio/pagina",
        pdf_url="https://www.gov.br/icmbio/mamiferos.pdf",
        anchor_text="Volume II — Mamíferos",
        category="livro-vermelho",
        volume="mamiferos",
        discovered_at=datetime(2026, 7, 11, tzinfo=UTC),
    )


def test_writes_utf8_jsonl(tmp_path: Path) -> None:
    output = tmp_path / "documents.jsonl"

    write_documents_atomic(output, [_document()])

    raw = output.read_text(encoding="utf-8")
    payload = json.loads(raw)
    assert payload["title"] == "Volume II — Mamíferos"
    assert raw.endswith("\n")


def test_preserves_previous_snapshot_when_replace_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "documents.jsonl"
    output.write_text("anterior\n", encoding="utf-8")

    def fail_replace(source: str | Path, destination: str | Path) -> None:
        del source, destination
        raise PermissionError("locked")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(PermissionError):
        write_documents_atomic(output, [_document()])

    assert output.read_text(encoding="utf-8") == "anterior\n"
    assert list(tmp_path.glob("*.tmp")) == []


def test_empty_success_creates_empty_snapshot(tmp_path: Path) -> None:
    output = tmp_path / "documents.jsonl"

    write_documents_atomic(output, [])

    assert output.read_bytes() == b""
