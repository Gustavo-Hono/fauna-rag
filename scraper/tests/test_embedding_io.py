from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fauna_rag_scraper.downloading.io import InputDataError
from fauna_rag_scraper.embeddings.io import (
    EmbeddingStateError,
    append_embeddings,
    inspect_embeddings,
    load_checkpoint,
    read_embedding_manifests,
    reconcile_checkpoint,
    repair_partial_last_line,
    truncate_embeddings,
)
from fauna_rag_scraper.embeddings.models import EmbeddedChunk, EmbeddingCheckpoint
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

SHA256 = "a" * 64
CHUNKS_SHA256 = "b" * 64
NOW = datetime(2026, 8, 12, tzinfo=UTC)


def _embedding(index: int) -> EmbeddedChunk:
    text_sha256 = hashlib.sha256(f"chunk {index}".encode()).hexdigest()
    return EmbeddedChunk(
        chunk_id=f"{DOCUMENT_ID}-aaaaaaaaaaaa-p{index + 1:04d}-c000",
        chunk_index=index,
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        text_sha256=text_sha256,
        embedding=(0.1, 0.2, 0.3),
        embedding_dimensions=3,
        embedding_model="text-multilingual-embedding-002",
        token_count=2,
        extraction_version="v1",
        chunking_version="v1",
    )


def test_repairs_partial_line_and_truncates_unconfirmed_embeddings(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.jsonl"
    append_embeddings(path, [_embedding(0), _embedding(1)])
    with path.open("ab") as output:
        output.write(b'{"chunk_id":')

    assert repair_partial_last_line(path)
    assert (
        inspect_embeddings(
            path,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            embedding_version="v1",
            embedding_model="text-multilingual-embedding-002",
            embedding_dimensions=3,
        )
        == 2
    )

    truncate_embeddings(path, 1)

    assert len(path.read_text().splitlines()) == 1


def test_reconcile_accepts_jsonl_ahead_but_rejects_checkpoint_ahead() -> None:
    checkpoint = EmbeddingCheckpoint(
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        chunking_version="v1",
        chunks_sha256=CHUNKS_SHA256,
        total_chunks=2,
        next_chunk_index=1,
        embedded_chunks=1,
        embedding_model="text-multilingual-embedding-002",
        embedding_dimensions=3,
        batch_size=1,
        request_count=1,
        input_token_count=2,
        input_character_count=7,
        started_at=NOW,
        updated_at=NOW,
    )

    reconciled = reconcile_checkpoint(
        checkpoint=checkpoint,
        embedded_count=2,
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        chunking_version="v1",
        chunks_sha256=CHUNKS_SHA256,
        total_chunks=2,
        embedding_version="v1",
        embedding_model="text-multilingual-embedding-002",
        embedding_dimensions=3,
        batch_size=1,
        now=NOW,
    )

    assert reconciled.embedded_chunks == 1
    with pytest.raises(EmbeddingStateError, match="à frente"):
        reconcile_checkpoint(
            checkpoint=checkpoint,
            embedded_count=0,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            chunks_sha256=CHUNKS_SHA256,
            total_chunks=2,
            embedding_version="v1",
            embedding_model="text-multilingual-embedding-002",
            embedding_dimensions=3,
            batch_size=1,
            now=NOW,
        )


def test_rejects_other_chunks_hash_model_and_corrupt_checkpoint(tmp_path: Path) -> None:
    checkpoint = EmbeddingCheckpoint(
        document_id=DOCUMENT_ID,
        document_sha256=SHA256,
        extraction_version="v1",
        chunking_version="v1",
        chunks_sha256="c" * 64,
        total_chunks=1,
        next_chunk_index=0,
        embedding_model="outro-modelo",
        embedding_dimensions=3,
        batch_size=1,
        started_at=NOW,
        updated_at=NOW,
    )
    with pytest.raises(EmbeddingStateError, match="outra entrada"):
        reconcile_checkpoint(
            checkpoint=checkpoint,
            embedded_count=0,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            chunks_sha256=CHUNKS_SHA256,
            total_chunks=1,
            embedding_version="v1",
            embedding_model="text-multilingual-embedding-002",
            embedding_dimensions=3,
            batch_size=1,
            now=NOW,
        )

    path = tmp_path / "checkpoint.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(EmbeddingStateError, match="inválido"):
        load_checkpoint(path)


def test_reconcile_rejects_orphan_embeddings_without_checkpoint() -> None:
    with pytest.raises(EmbeddingStateError, match="sem checkpoint"):
        reconcile_checkpoint(
            checkpoint=None,
            embedded_count=1,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            chunks_sha256=CHUNKS_SHA256,
            total_chunks=1,
            embedding_version="v1",
            embedding_model="text-multilingual-embedding-002",
            embedding_dimensions=3,
            batch_size=1,
            now=NOW,
        )


@pytest.mark.parametrize(
    ("embeddings", "message"),
    [
        ([_embedding(0), _embedding(2)], "lacuna"),
        ([_embedding(0).model_copy(update={"document_sha256": "c" * 64})], "outra execução"),
        ([_embedding(0).model_copy(update={"embedding_model": "outro-modelo"})], "outra execução"),
        ([_embedding(0).model_copy(update={"embedding_dimensions": 2})], "inválido"),
    ],
)
def test_inspect_rejects_gaps_foreign_identity_and_invalid_dimensions(
    tmp_path: Path,
    embeddings: list[EmbeddedChunk],
    message: str,
) -> None:
    path = tmp_path / "embeddings.jsonl"
    append_embeddings(path, embeddings)

    with pytest.raises(EmbeddingStateError, match=message):
        inspect_embeddings(
            path,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            embedding_version="v1",
            embedding_model="text-multilingual-embedding-002",
            embedding_dimensions=3,
        )


@pytest.mark.parametrize("payload", [b"\n", b"\xff\n", b"{}\n"])
def test_inspect_rejects_empty_non_utf8_and_invalid_lines(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "embeddings.jsonl"
    path.write_bytes(payload)

    with pytest.raises(EmbeddingStateError):
        inspect_embeddings(
            path,
            document_id=DOCUMENT_ID,
            document_sha256=SHA256,
            extraction_version="v1",
            chunking_version="v1",
            embedding_version="v1",
            embedding_model="text-multilingual-embedding-002",
            embedding_dimensions=3,
        )


def test_truncate_rejects_missing_confirmed_lines_without_replacing_source(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.jsonl"
    append_embeddings(path, [_embedding(0)])
    original = path.read_bytes()

    with pytest.raises(EmbeddingStateError, match="menos linhas"):
        truncate_embeddings(path, 2)
    with pytest.raises(ValueError, match="inválido"):
        truncate_embeddings(path, -1)

    assert path.read_bytes() == original
    assert list(tmp_path.glob(".*.tmp")) == []


def test_embedding_snapshot_accepts_exact_duplicate_and_rejects_conflict(tmp_path: Path) -> None:
    download = download_manifest(b"%PDF-embedding-snapshot")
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
    path = tmp_path / "documents-embedded.jsonl"
    path.write_text(
        f"{manifest.model_dump_json()}\n\n{manifest.model_dump_json()}\n",
        encoding="utf-8",
    )

    assert read_embedding_manifests(path) == [manifest]

    conflicting = manifest.model_copy(update={"embeddings_sha256": "f" * 64})
    path.write_text(
        f"{manifest.model_dump_json()}\n{conflicting.model_dump_json()}\n",
        encoding="utf-8",
    )
    with pytest.raises(InputDataError, match="conflitante"):
        read_embedding_manifests(path)
