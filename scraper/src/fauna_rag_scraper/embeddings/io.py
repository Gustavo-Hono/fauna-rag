"""Persistência local, reconciliação e snapshots dos embeddings."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.downloading.io import InputDataError
from fauna_rag_scraper.embeddings.models import (
    EmbeddedChunk,
    EmbeddingCheckpoint,
    EmbeddingManifest,
)
from fauna_rag_scraper.extraction.io import repair_partial_last_line
from fauna_rag_scraper.jsonl import write_json_atomic


class EmbeddingStateError(RuntimeError):
    """O progresso local é corrompido ou incompatível."""


def append_embeddings(path: Path, embeddings: Iterable[EmbeddedChunk]) -> int:
    materialized = tuple(embeddings)
    if not materialized:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        for embedding in materialized:
            output.write(embedding.model_dump_json())
            output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    return len(materialized)


def write_checkpoint(path: Path, checkpoint: EmbeddingCheckpoint) -> None:
    write_json_atomic(path, checkpoint.model_dump_json())


def load_checkpoint(path: Path) -> EmbeddingCheckpoint | None:
    try:
        payload = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as error:
        raise EmbeddingStateError("não foi possível ler o checkpoint") from error
    try:
        return EmbeddingCheckpoint.model_validate_json(payload)
    except ValidationError as error:
        raise EmbeddingStateError("checkpoint de embeddings é inválido") from error


def inspect_embeddings(
    path: Path,
    *,
    document_id: str,
    document_sha256: str,
    extraction_version: str,
    chunking_version: str,
    embedding_version: str,
    embedding_model: str,
    embedding_dimensions: int,
) -> int:
    if not path.exists():
        return 0
    count = 0
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    raise EmbeddingStateError(f"linha vazia em embeddings.jsonl: {line_number}")
                try:
                    embedded = EmbeddedChunk.model_validate_json(line)
                except ValidationError as error:
                    raise EmbeddingStateError(
                        f"embedding inválido em embeddings.jsonl: {line_number}"
                    ) from error
                if (
                    embedded.document_id != document_id
                    or embedded.document_sha256 != document_sha256
                    or embedded.extraction_version != extraction_version
                    or embedded.chunking_version != chunking_version
                    or embedded.embedding_version != embedding_version
                    or embedded.embedding_model != embedding_model
                    or embedded.embedding_dimensions != embedding_dimensions
                ):
                    raise EmbeddingStateError("embeddings.jsonl pertence a outra execução")
                if embedded.chunk_index != count:
                    raise EmbeddingStateError("embeddings.jsonl contém lacuna ou duplicata")
                count += 1
    except UnicodeError as error:
        raise EmbeddingStateError("embeddings.jsonl não contém UTF-8 válido") from error
    return count


def reconcile_checkpoint(
    *,
    checkpoint: EmbeddingCheckpoint | None,
    embedded_count: int,
    document_id: str,
    document_sha256: str,
    extraction_version: str,
    chunking_version: str,
    chunks_sha256: str,
    total_chunks: int,
    embedding_version: str,
    embedding_model: str,
    embedding_dimensions: int,
    batch_size: int,
    now: datetime,
) -> EmbeddingCheckpoint:
    if checkpoint is None:
        if embedded_count:
            raise EmbeddingStateError("embeddings sem checkpoint não estão confirmados")
        return EmbeddingCheckpoint(
            document_id=document_id,
            document_sha256=document_sha256,
            extraction_version=extraction_version,
            chunking_version=chunking_version,
            chunks_sha256=chunks_sha256,
            total_chunks=total_chunks,
            next_chunk_index=0,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            embedding_version=embedding_version,
            batch_size=batch_size,
            started_at=now,
            updated_at=now,
        )
    if (
        checkpoint.document_id != document_id
        or checkpoint.document_sha256 != document_sha256
        or checkpoint.extraction_version != extraction_version
        or checkpoint.chunking_version != chunking_version
        or checkpoint.chunks_sha256 != chunks_sha256
        or checkpoint.total_chunks != total_chunks
        or checkpoint.embedding_version != embedding_version
        or checkpoint.embedding_model != embedding_model
        or checkpoint.embedding_dimensions != embedding_dimensions
        or checkpoint.batch_size != batch_size
    ):
        raise EmbeddingStateError("checkpoint pertence a outra entrada, modelo ou versão")
    if checkpoint.embedded_chunks > embedded_count:
        raise EmbeddingStateError("checkpoint está à frente do embeddings.jsonl")
    return checkpoint.model_copy(update={"updated_at": now})


def truncate_embeddings(path: Path, confirmed_count: int) -> None:
    if confirmed_count < 0:
        raise ValueError("confirmed_count inválido")
    if not path.exists():
        if confirmed_count:
            raise EmbeddingStateError("embeddings confirmados não existem")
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
            raise EmbeddingStateError("embeddings.jsonl possui menos linhas que o checkpoint")
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def read_embedding_manifests(
    path: Path,
    *,
    missing_ok: bool = False,
) -> list[EmbeddingManifest]:
    try:
        source = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        if missing_ok:
            return []
        raise InputDataError(f"não foi possível ler {path}") from None
    except OSError as error:
        raise InputDataError(f"não foi possível ler {path}") from error

    manifests: list[EmbeddingManifest] = []
    by_id: dict[str, EmbeddingManifest] = {}
    with source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                manifest = EmbeddingManifest.model_validate_json(line)
            except ValidationError as error:
                raise InputDataError(
                    f"manifesto de embeddings inválido na linha {line_number}"
                ) from error
            previous = by_id.get(manifest.document_id)
            if previous is not None and previous != manifest:
                raise InputDataError(f"manifesto conflitante na linha {line_number}")
            if previous is None:
                by_id[manifest.document_id] = manifest
                manifests.append(manifest)
    return manifests


__all__ = [
    "EmbeddingStateError",
    "append_embeddings",
    "inspect_embeddings",
    "load_checkpoint",
    "read_embedding_manifests",
    "reconcile_checkpoint",
    "repair_partial_last_line",
    "truncate_embeddings",
    "write_checkpoint",
]
