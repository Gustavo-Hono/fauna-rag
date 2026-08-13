from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from fauna_rag_scraper.embeddings.models import (
    EmbeddedChunk,
    EmbeddingCheckpoint,
    EmbeddingManifest,
)
from fauna_rag_scraper.extraction.models import ExtractedPage
from pdf_fixtures import (
    DOCUMENT_ID,
    chunking_manifest,
    download_manifest,
    embedded_chunk,
    embedding_manifest,
    extraction_manifest,
    text_chunk,
)

NOW = datetime(2026, 8, 12, tzinfo=UTC)


def _embedded_data() -> dict[str, object]:
    chunk = text_chunk("a" * 64, 0, "texto")
    return embedded_chunk(chunk, (0.1, 0.2, 0.3)).model_dump()


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"embedding_dimensions": 2}, "dimensão"),
        ({"embedding": (0.1, float("nan"), 0.3)}, "não finito"),
        ({"embedding": (0.1, float("inf"), 0.3)}, "não finito"),
    ],
)
def test_embedded_chunk_rejects_invalid_vector(
    updates: dict[str, object],
    message: str,
) -> None:
    data = _embedded_data()
    data.update(updates)

    with pytest.raises(ValidationError, match=message):
        EmbeddedChunk.model_validate(data)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"embedded_chunks": 1}, "próximo índice"),
        ({"next_chunk_index": 3, "embedded_chunks": 3}, "ultrapassa"),
        (
            {"status": "completed", "next_chunk_index": 1, "embedded_chunks": 1},
            "completo",
        ),
    ],
)
def test_embedding_checkpoint_rejects_inconsistent_progress(
    updates: dict[str, object],
    message: str,
) -> None:
    data: dict[str, object] = {
        "document_id": DOCUMENT_ID,
        "document_sha256": "a" * 64,
        "extraction_version": "v1",
        "chunking_version": "v1",
        "chunks_sha256": "b" * 64,
        "total_chunks": 2,
        "next_chunk_index": 0,
        "embedded_chunks": 0,
        "embedding_model": "text-multilingual-embedding-002",
        "embedding_dimensions": 3,
        "batch_size": 2,
        "started_at": NOW,
        "updated_at": NOW,
    }
    data.update(updates)

    with pytest.raises(ValidationError, match=message):
        EmbeddingCheckpoint.model_validate(data)


def test_embedding_manifest_must_cover_every_chunk() -> None:
    download = download_manifest(b"%PDF-embedding-model")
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
    chunking = chunking_manifest(extraction, [chunk])
    manifest = embedding_manifest(chunking, [embedded_chunk(chunk, (0.1, 0.2, 0.3))])
    data = manifest.model_dump()
    data["embedded_chunks"] = 2

    with pytest.raises(ValidationError, match="todos os chunks"):
        EmbeddingManifest.model_validate(data)
