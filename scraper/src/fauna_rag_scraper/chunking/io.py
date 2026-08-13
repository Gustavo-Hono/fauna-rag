"""Persistência local, reconciliação e snapshots do chunking."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.chunking.models import (
    ChunkingCheckpoint,
    ChunkingManifest,
    TextChunk,
)
from fauna_rag_scraper.downloading.io import InputDataError
from fauna_rag_scraper.extraction.io import repair_partial_last_line
from fauna_rag_scraper.jsonl import write_json_atomic


class ChunkingStateError(RuntimeError):
    """O progresso local é corrompido ou incompatível."""


def append_chunks(path: Path, chunks: Iterable[TextChunk]) -> int:
    materialized = tuple(chunks)
    if not materialized:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        for chunk in materialized:
            output.write(chunk.model_dump_json())
            output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    return len(materialized)


def write_checkpoint(path: Path, checkpoint: ChunkingCheckpoint) -> None:
    write_json_atomic(path, checkpoint.model_dump_json())


def load_checkpoint(path: Path) -> ChunkingCheckpoint | None:
    try:
        payload = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ChunkingStateError("não foi possível ler o checkpoint") from error
    try:
        return ChunkingCheckpoint.model_validate_json(payload)
    except ValidationError as error:
        raise ChunkingStateError("checkpoint de chunking é inválido") from error


def inspect_chunks(
    path: Path,
    *,
    document_id: str,
    document_sha256: str,
    extraction_version: str,
    chunking_version: str,
) -> int:
    if not path.exists():
        return 0
    count = 0
    previous_page = -1
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    raise ChunkingStateError(f"linha vazia em chunks.jsonl: {line_number}")
                try:
                    chunk = TextChunk.model_validate_json(line)
                except ValidationError as error:
                    raise ChunkingStateError(
                        f"chunk inválido em chunks.jsonl: {line_number}"
                    ) from error
                if (
                    chunk.document_id != document_id
                    or chunk.document_sha256 != document_sha256
                    or chunk.extraction_version != extraction_version
                    or chunk.chunking_version != chunking_version
                ):
                    raise ChunkingStateError("chunks.jsonl pertence a outra execução")
                if chunk.chunk_index != count:
                    raise ChunkingStateError("chunks.jsonl contém lacuna ou duplicata")
                if chunk.pdf_page_index_start < previous_page:
                    raise ChunkingStateError("chunks.jsonl está fora da ordem de páginas")
                previous_page = chunk.pdf_page_index_start
                count += 1
    except UnicodeError as error:
        raise ChunkingStateError("chunks.jsonl não contém UTF-8 válido") from error
    return count


def reconcile_checkpoint(
    *,
    checkpoint: ChunkingCheckpoint | None,
    chunk_count: int,
    document_id: str,
    document_sha256: str,
    extraction_version: str,
    chunking_version: str,
    pages_sha256: str,
    total_pages: int,
    now: datetime,
) -> ChunkingCheckpoint:
    if checkpoint is None:
        if chunk_count:
            raise ChunkingStateError("chunks sem checkpoint não estão confirmados")
        return ChunkingCheckpoint(
            document_id=document_id,
            document_sha256=document_sha256,
            extraction_version=extraction_version,
            chunking_version=chunking_version,
            pages_sha256=pages_sha256,
            total_pages=total_pages,
            next_page_index=0,
            started_at=now,
            updated_at=now,
        )
    if (
        checkpoint.document_id != document_id
        or checkpoint.document_sha256 != document_sha256
        or checkpoint.extraction_version != extraction_version
        or checkpoint.chunking_version != chunking_version
        or checkpoint.pages_sha256 != pages_sha256
        or checkpoint.total_pages != total_pages
    ):
        raise ChunkingStateError("checkpoint pertence a outra entrada ou versão")
    if checkpoint.chunk_count > chunk_count:
        raise ChunkingStateError("checkpoint está à frente do chunks.jsonl")
    return checkpoint.model_copy(update={"updated_at": now})


def truncate_chunks(path: Path, confirmed_count: int) -> None:
    if confirmed_count < 0:
        raise ValueError("confirmed_count inválido")
    if not path.exists():
        if confirmed_count:
            raise ChunkingStateError("chunks confirmados não existem")
        return
    temporary_path: Path | None = None
    written = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with path.open("r", encoding="utf-8") as source:
                for line in source:
                    if written == confirmed_count:
                        break
                    temporary.write(line)
                    written += 1
            temporary.flush()
            os.fsync(temporary.fileno())
        if written != confirmed_count:
            raise ChunkingStateError("chunks.jsonl possui menos linhas que o checkpoint")
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def read_chunking_manifests(
    path: Path,
    *,
    missing_ok: bool = False,
) -> list[ChunkingManifest]:
    try:
        source = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        if missing_ok:
            return []
        raise InputDataError(f"não foi possível ler {path}") from None
    except OSError as error:
        raise InputDataError(f"não foi possível ler {path}") from error

    manifests: list[ChunkingManifest] = []
    by_id: dict[str, ChunkingManifest] = {}
    with source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                manifest = ChunkingManifest.model_validate_json(line)
            except ValidationError as error:
                raise InputDataError(
                    f"manifesto de chunking inválido na linha {line_number}"
                ) from error
            previous = by_id.get(manifest.document_id)
            if previous is not None and previous != manifest:
                raise InputDataError(f"manifesto conflitante na linha {line_number}")
            if previous is None:
                by_id[manifest.document_id] = manifest
                manifests.append(manifest)
    return manifests


__all__ = [
    "ChunkingStateError",
    "append_chunks",
    "inspect_chunks",
    "load_checkpoint",
    "read_chunking_manifests",
    "reconcile_checkpoint",
    "repair_partial_last_line",
    "truncate_chunks",
    "write_checkpoint",
]
