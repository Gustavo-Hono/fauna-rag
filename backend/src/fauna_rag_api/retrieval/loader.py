"""Carrega o índice publicado e valida todo o alinhamento citável."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
from pydantic import ValidationError

from fauna_rag_scraper.chunking.models import TextChunk
from fauna_rag_scraper.indexing.builder import IndexBuildError, validate_faiss_index
from fauna_rag_scraper.indexing.models import (
    INDEX_VERSION,
    IndexArtifact,
    IndexDocument,
    KnowledgeIndexManifest,
    VectorMapEntry,
    corpus_identity,
)
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage

_MAX_MANIFEST_BYTES = 4 * 1024 * 1024


class KnowledgeLoadError(RuntimeError):
    """O índice remoto ou seu cache local não satisfazem o manifesto."""


@dataclass(frozen=True, slots=True)
class LoadedKnowledgeIndex:
    manifest: KnowledgeIndexManifest
    index: Any
    chunks: tuple[TextChunk, ...]
    vector_map: tuple[VectorMapEntry, ...]
    cache_hits: int


class KnowledgeIndexLoader:
    """Materializa os três artefatos e só publica um runtime após validação total."""

    def __init__(
        self,
        *,
        storage: ExtractionArtifactStorage,
        cache_directory: Path,
        storage_prefix: str,
        logger: logging.Logger,
    ) -> None:
        self._storage = storage
        self._cache_directory = cache_directory
        self._storage_prefix = storage_prefix.strip("/")
        self._logger = logger
        self.runtime: LoadedKnowledgeIndex | None = None

    async def load(self) -> LoadedKnowledgeIndex:
        payload = await self._storage.read_artifact(
            f"{self._storage_prefix}/latest.json",
            max_size_bytes=_MAX_MANIFEST_BYTES,
        )
        if payload is None:
            raise KnowledgeLoadError("latest.json do índice não existe")
        try:
            manifest = KnowledgeIndexManifest.model_validate_json(payload)
        except ValidationError as error:
            raise KnowledgeLoadError("latest.json do índice é inválido") from error
        if manifest.index_version != INDEX_VERSION:
            raise KnowledgeLoadError("index_version não é suportada pelo backend")
        expected_sha256, expected_version = corpus_identity(
            documents=manifest.documents,
            embedding_provider=manifest.embedding_provider,
            embedding_model=manifest.embedding_model,
            embedding_dimensions=manifest.embedding_dimensions,
            embedding_task_type=manifest.embedding_task_type,
            embedding_version=manifest.embedding_version,
            chunking_version=manifest.chunking_version,
        )
        if (
            manifest.corpus_sha256 != expected_sha256
            or manifest.corpus_version != expected_version
            or any(
                document.embedding_version != manifest.embedding_version
                or document.chunking_version != manifest.chunking_version
                for document in manifest.documents
            )
        ):
            raise KnowledgeLoadError("identidade canônica do corpus é inválida")

        directory = self._cache_directory / manifest.corpus_version / manifest.index_version
        prefix = (
            f"{self._storage_prefix}/versions/{manifest.corpus_version}/{manifest.index_version}"
        )
        materialized: list[tuple[Path, bool]] = []
        for name, artifact in (
            ("knowledge.index", manifest.index_artifact),
            ("chunks.jsonl", manifest.chunks_artifact),
            ("vector-map.jsonl", manifest.vector_map_artifact),
        ):
            materialized.append(
                await self._materialize(
                    key=f"{prefix}/{name}",
                    destination=directory / name,
                    artifact=artifact,
                )
            )

        runtime = await asyncio.to_thread(
            _load_runtime,
            manifest,
            materialized[0][0],
            materialized[1][0],
            materialized[2][0],
            sum(int(cache_hit) for _path, cache_hit in materialized),
        )
        self.runtime = runtime
        log_event(
            self._logger,
            logging.INFO,
            "knowledge_index_loaded",
            corpus_version=manifest.corpus_version,
            index_version=manifest.index_version,
            document_count=manifest.document_count,
            chunk_count=manifest.chunk_count,
            cache_hits=runtime.cache_hits,
        )
        return runtime

    async def _materialize(
        self,
        *,
        key: str,
        destination: Path,
        artifact: IndexArtifact,
    ) -> tuple[Path, bool]:
        if destination.exists():
            try:
                _validate_file(destination, artifact)
            except KnowledgeLoadError:
                destination.unlink(missing_ok=True)
            else:
                return destination, True

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.part.{uuid.uuid4().hex}")
        try:
            stored = await self._storage.download_artifact(key, temporary)
            if (
                stored.provider != artifact.storage_provider
                or stored.uri != artifact.storage_uri
                or stored.sha256 != artifact.sha256
                or stored.size != artifact.content_length
            ):
                raise KnowledgeLoadError(f"metadados remotos de {destination.name} divergem")
            _validate_file(temporary, artifact)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return destination, False


def _validate_file(path: Path, artifact: IndexArtifact) -> None:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
                size += len(block)
    except OSError as error:
        raise KnowledgeLoadError(f"não foi possível ler {path.name}") from error
    if size != artifact.content_length or digest.hexdigest() != artifact.sha256:
        raise KnowledgeLoadError(f"hash ou tamanho de {path.name} diverge")


def _load_runtime(
    manifest: KnowledgeIndexManifest,
    index_path: Path,
    chunks_path: Path,
    vector_map_path: Path,
    cache_hits: int,
) -> LoadedKnowledgeIndex:
    try:
        validate_faiss_index(
            index_path,
            dimensions=manifest.embedding_dimensions,
            chunk_count=manifest.chunk_count,
        )
        index = faiss.read_index(str(index_path))
    except (IndexBuildError, RuntimeError) as error:
        raise KnowledgeLoadError("knowledge.index não pôde ser carregado") from error

    chunks, vector_map = _read_aligned_metadata(chunks_path, vector_map_path, manifest)
    return LoadedKnowledgeIndex(manifest, index, chunks, vector_map, cache_hits)


def _read_aligned_metadata(
    chunks_path: Path,
    vector_map_path: Path,
    manifest: KnowledgeIndexManifest,
) -> tuple[tuple[TextChunk, ...], tuple[VectorMapEntry, ...]]:
    chunks: list[TextChunk] = []
    mappings: list[VectorMapEntry] = []
    expected_documents = tuple(
        document for document in manifest.documents for _ in range(document.chunk_count)
    )
    document_counts: dict[str, int] = {}
    missing = object()
    try:
        with chunks_path.open("r", encoding="utf-8") as chunk_source:
            with vector_map_path.open("r", encoding="utf-8") as map_source:
                pairs = itertools.zip_longest(chunk_source, map_source, fillvalue=missing)
                for vector_index, (chunk_line, map_line) in enumerate(pairs):
                    if chunk_line is missing or map_line is missing:
                        raise KnowledgeLoadError(
                            "chunks.jsonl e vector-map.jsonl possuem contagens diferentes"
                        )
                    if not isinstance(chunk_line, str) or not isinstance(map_line, str):
                        raise KnowledgeLoadError("metadado inesperado no índice")
                    if not chunk_line.strip() or not map_line.strip():
                        raise KnowledgeLoadError("metadado vazio no índice")
                    try:
                        chunk = TextChunk.model_validate_json(chunk_line)
                        mapping = VectorMapEntry.model_validate_json(map_line)
                    except ValidationError as error:
                        raise KnowledgeLoadError("metadado inválido no índice") from error
                    if vector_index >= len(expected_documents):
                        raise KnowledgeLoadError("metadados excedem chunk_count")
                    _validate_alignment(
                        chunk,
                        mapping,
                        expected_documents[vector_index],
                        vector_index=vector_index,
                        expected_chunk_index=document_counts.get(chunk.document_id, 0),
                    )
                    document_counts[chunk.document_id] = chunk.chunk_index + 1
                    chunks.append(chunk)
                    mappings.append(mapping)
    except UnicodeError as error:
        raise KnowledgeLoadError("metadados do índice não são UTF-8 válido") from error
    except OSError as error:
        raise KnowledgeLoadError("não foi possível abrir metadados do índice") from error

    if len(chunks) != manifest.chunk_count:
        raise KnowledgeLoadError("metadados não cobrem chunk_count")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise KnowledgeLoadError("chunks.jsonl contém chunk_id duplicado")
    return tuple(chunks), tuple(mappings)


def _validate_alignment(
    chunk: TextChunk,
    mapping: VectorMapEntry,
    document: IndexDocument,
    *,
    vector_index: int,
    expected_chunk_index: int,
) -> None:
    text_sha256 = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    if chunk.text_sha256 != text_sha256:
        raise KnowledgeLoadError("text_sha256 do chunk é inválido")
    if (
        chunk.document_id != document.document_id
        or chunk.document_sha256 != document.document_sha256
        or chunk.title != document.title
        or chunk.source_url != document.source_url
        or chunk.extraction_version != document.extraction_version
        or chunk.chunking_version != document.chunking_version
        or chunk.chunk_index != expected_chunk_index
    ):
        raise KnowledgeLoadError("chunk diverge da identidade ou ordem do corpus")
    if (
        mapping.vector_index != vector_index
        or mapping.chunk_id != chunk.chunk_id
        or mapping.chunk_index != chunk.chunk_index
        or mapping.document_id != chunk.document_id
        or mapping.document_sha256 != chunk.document_sha256
        or mapping.text_sha256 != chunk.text_sha256
    ):
        raise KnowledgeLoadError("vector-map.jsonl não corresponde ao chunk")
