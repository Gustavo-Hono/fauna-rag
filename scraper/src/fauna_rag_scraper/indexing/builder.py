"""Construção determinística de um índice FAISS exato para o corpus."""

from __future__ import annotations

import hashlib
import itertools
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO, cast

import faiss
import numpy as np
from pydantic import ValidationError

from fauna_rag_scraper.chunking.models import TextChunk
from fauna_rag_scraper.embeddings.models import EmbeddedChunk, EmbeddingManifest
from fauna_rag_scraper.indexing.cache import IndexInputPaths, inspect_file
from fauna_rag_scraper.indexing.models import VectorMapEntry


class IndexBuildError(RuntimeError):
    """As entradas não permitem construir um índice íntegro."""


@dataclass(frozen=True, slots=True)
class BuiltFile:
    path: Path
    sha256: str
    content_length: int


@dataclass(frozen=True, slots=True)
class BuiltIndex:
    index: BuiltFile
    chunks: BuiltFile
    vector_map: BuiltFile
    chunk_count: int


def build_index(
    *,
    documents: tuple[tuple[EmbeddingManifest, IndexInputPaths], ...],
    output_directory: Path,
    dimensions: int,
    batch_size: int,
) -> BuiltIndex:
    """Percorre pares de JSONL sem materializar todos os vetores em Python."""

    if not documents:
        raise IndexBuildError("não há documentos para indexar")
    if dimensions <= 0 or batch_size <= 0:
        raise IndexBuildError("dimensão ou batch inválido")
    output_directory.mkdir(parents=True, exist_ok=True)
    chunks_path = output_directory / "chunks.jsonl"
    vector_map_path = output_directory / "vector-map.jsonl"
    index_path = output_directory / "knowledge.index"
    temporary_paths: list[Path] = []
    index = faiss.IndexFlatIP(dimensions)
    vector_batch: list[tuple[float, ...]] = []
    vector_index = 0

    try:
        chunks_temp, chunks_output = _temporary_text_file(chunks_path)
        map_temp, map_output = _temporary_text_file(vector_map_path)
        temporary_paths.extend((chunks_temp, map_temp))
        with chunks_output, map_output:
            for manifest, paths in documents:
                document_count = 0
                for chunk, embedded in _paired_records(manifest, paths):
                    _validate_pair(
                        chunk,
                        embedded,
                        manifest,
                        expected_chunk_index=document_count,
                    )
                    chunks_output.write(chunk.model_dump_json())
                    chunks_output.write("\n")
                    map_output.write(
                        VectorMapEntry(
                            vector_index=vector_index,
                            chunk_id=chunk.chunk_id,
                            chunk_index=chunk.chunk_index,
                            document_id=chunk.document_id,
                            document_sha256=chunk.document_sha256,
                            text_sha256=chunk.text_sha256,
                        ).model_dump_json()
                    )
                    map_output.write("\n")
                    vector_batch.append(embedded.embedding)
                    document_count += 1
                    vector_index += 1
                    if len(vector_batch) == batch_size:
                        _add_vectors(index, vector_batch, dimensions)
                        vector_batch.clear()
                if document_count != manifest.chunk_count:
                    raise IndexBuildError(
                        f"documento {manifest.document_id} possui contagem divergente"
                    )
            if vector_batch:
                _add_vectors(index, vector_batch, dimensions)
                vector_batch.clear()
            for output in (chunks_output, map_output):
                output.flush()
                os.fsync(output.fileno())

        if vector_index <= 0 or int(index.ntotal) != vector_index:
            raise IndexBuildError("índice FAISS está vazio ou incompleto")
        index_temp = _temporary_binary_path(index_path)
        temporary_paths.append(index_temp)
        faiss.write_index(index, str(index_temp))
        with index_temp.open("rb") as handle:
            os.fsync(handle.fileno())
        validate_faiss_index(index_temp, dimensions=dimensions, chunk_count=vector_index)

        os.replace(chunks_temp, chunks_path)
        os.replace(map_temp, vector_map_path)
        os.replace(index_temp, index_path)
        temporary_paths.clear()
    except BaseException:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)
        raise

    index_info = inspect_file(index_path)
    chunks_info = inspect_file(chunks_path)
    map_info = inspect_file(vector_map_path)
    return BuiltIndex(
        index=BuiltFile(index_path, index_info.sha256, index_info.content_length),
        chunks=BuiltFile(chunks_path, chunks_info.sha256, chunks_info.content_length),
        vector_map=BuiltFile(vector_map_path, map_info.sha256, map_info.content_length),
        chunk_count=vector_index,
    )


def validate_faiss_index(path: Path, *, dimensions: int, chunk_count: int) -> None:
    """Reabre o binário e verifica sua estrutura e vetores extremos."""

    if dimensions <= 0 or chunk_count <= 0:
        raise IndexBuildError("dimensão ou contagem esperada do índice é inválida")
    try:
        index = faiss.read_index(str(path))
    except RuntimeError as error:
        raise IndexBuildError("knowledge.index não pôde ser reconstruído") from error
    if (
        type(index).__name__ != "IndexFlatIP"
        or int(index.d) != dimensions
        or int(index.ntotal) != chunk_count
        or int(index.metric_type) != int(faiss.METRIC_INNER_PRODUCT)
    ):
        raise IndexBuildError("knowledge.index possui estrutura inesperada")
    for position in {0, chunk_count - 1}:
        vector = np.asarray(index.reconstruct(position), dtype=np.float32)
        if vector.shape != (dimensions,) or not bool(np.isfinite(vector).all()):
            raise IndexBuildError("knowledge.index contém vetor inválido")
        if not bool(np.isclose(np.linalg.norm(vector), 1.0, rtol=1e-5, atol=1e-6)):
            raise IndexBuildError("knowledge.index contém vetor não normalizado")


def _paired_records(
    manifest: EmbeddingManifest,
    paths: IndexInputPaths,
) -> Iterator[tuple[TextChunk, EmbeddedChunk]]:
    try:
        chunks_source = paths.chunks.open("r", encoding="utf-8")
    except OSError as error:
        raise IndexBuildError("não foi possível abrir uma entrada do índice") from error
    try:
        embeddings_source = paths.embeddings.open("r", encoding="utf-8")
    except OSError as error:
        chunks_source.close()
        raise IndexBuildError("não foi possível abrir uma entrada do índice") from error

    def records() -> Iterator[tuple[TextChunk, EmbeddedChunk]]:
        with chunks_source, embeddings_source:
            try:
                missing = object()
                pairs = itertools.zip_longest(chunks_source, embeddings_source, fillvalue=missing)
                for line_number, (chunk_line, embedding_line) in enumerate(pairs, 1):
                    if chunk_line is missing or embedding_line is missing:
                        raise IndexBuildError("chunks e embeddings possuem quantidades diferentes")
                    if not isinstance(chunk_line, str) or not isinstance(embedding_line, str):
                        raise IndexBuildError("entrada inesperada durante indexação")
                    if not chunk_line.strip() or not embedding_line.strip():
                        raise IndexBuildError(f"linha vazia na entrada do índice: {line_number}")
                    try:
                        chunk = TextChunk.model_validate_json(chunk_line)
                        embedded = EmbeddedChunk.model_validate_json(embedding_line)
                    except ValidationError as error:
                        raise IndexBuildError(
                            f"registro inválido na entrada do índice: {line_number}"
                        ) from error
                    yield chunk, embedded
            except UnicodeError as error:
                raise IndexBuildError("entrada do índice não é UTF-8 válido") from error

    return records()


def _validate_pair(
    chunk: TextChunk,
    embedded: EmbeddedChunk,
    manifest: EmbeddingManifest,
    *,
    expected_chunk_index: int,
) -> None:
    expected_text_sha256 = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    if chunk.text_sha256 != expected_text_sha256:
        raise IndexBuildError("text_sha256 do chunk é inválido")
    if (
        chunk.document_id != manifest.document_id
        or chunk.document_sha256 != manifest.document_sha256
        or chunk.extraction_version != manifest.extraction_version
        or chunk.chunking_version != manifest.chunking_version
        or chunk.chunk_index != expected_chunk_index
    ):
        raise IndexBuildError("chunk pertence a outro documento, versão ou posição")
    if (
        embedded.chunk_id != chunk.chunk_id
        or embedded.chunk_index != chunk.chunk_index
        or embedded.document_id != chunk.document_id
        or embedded.document_sha256 != chunk.document_sha256
        or embedded.text_sha256 != chunk.text_sha256
        or embedded.extraction_version != chunk.extraction_version
        or embedded.chunking_version != chunk.chunking_version
        or embedded.embedding_version != manifest.embedding_version
        or embedded.embedding_provider != manifest.embedding_provider
        or embedded.embedding_model != manifest.embedding_model
        or embedded.embedding_dimensions != manifest.embedding_dimensions
        or embedded.embedding_task_type != manifest.embedding_task_type
    ):
        raise IndexBuildError("embedding não corresponde ao chunk ou manifesto")


def _add_vectors(index: Any, values: list[tuple[float, ...]], dimensions: int) -> None:
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != dimensions:
        raise IndexBuildError("batch possui dimensão inesperada")
    if not bool(np.isfinite(vectors).all()):
        raise IndexBuildError("batch contém valor não finito")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if bool(np.any(norms <= 0)):
        raise IndexBuildError("embedding de norma zero não pode ser indexado")
    normalized = np.ascontiguousarray(vectors / norms, dtype=np.float32)
    index.add(normalized)


def _temporary_text_file(path: Path) -> tuple[Path, TextIO]:
    temporary = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    return Path(temporary.name), cast(TextIO, temporary)


def _temporary_binary_path(path: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    return Path(name)
