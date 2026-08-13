"""Embedding de consulta e busca exata no corpus carregado."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol
from uuid import UUID, uuid4

import numpy as np

from fauna_rag_api.retrieval.loader import LoadedKnowledgeIndex
from fauna_rag_api.schemas import RetrievalHit, RetrievalRequest, RetrievalResponse
from fauna_rag_scraper.embeddings.client import (
    EmbeddingBatch,
    EmbeddingTaskType,
    EmbeddingTransientError,
)
from fauna_rag_scraper.logging import log_event


class RetrievalIntegrityError(RuntimeError):
    """O cliente ou o vetor de consulta divergem do índice carregado."""


class UnknownDocumentFilterError(ValueError):
    """A requisição filtrou um documento ausente do corpus ativo."""


class QueryEmbeddingClient(Protocol):
    model: str
    dimensions: int

    async def embed(
        self,
        texts: tuple[str, ...],
        *,
        title: str | None = None,
        task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
    ) -> EmbeddingBatch: ...


class RetrievalService:
    """Normaliza a pergunta, gera um vetor de query e recupera evidências."""

    def __init__(
        self,
        *,
        runtime: LoadedKnowledgeIndex,
        embedding_client: QueryEmbeddingClient,
        default_top_k: int,
        min_score: float,
        max_attempts: int,
        retry_base_seconds: float,
        logger: logging.Logger,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if default_top_k <= 0 or not -1.0 <= min_score <= 1.0:
            raise RetrievalIntegrityError("configuração de retrieval inválida")
        manifest = runtime.manifest
        if embedding_client.model != manifest.embedding_model:
            raise RetrievalIntegrityError("modelo de query diverge do índice")
        if embedding_client.dimensions != manifest.embedding_dimensions:
            raise RetrievalIntegrityError("dimensão de query diverge do índice")
        if max_attempts <= 0 or retry_base_seconds < 0:
            raise RetrievalIntegrityError("configuração de retry inválida")
        self._runtime = runtime
        self._client = embedding_client
        self._default_top_k = min(default_top_k, 100)
        self._min_score = min_score
        self._max_attempts = max_attempts
        self._retry_base_seconds = retry_base_seconds
        self._logger = logger
        self._monotonic = monotonic
        self._sleep = sleep

    async def search(
        self,
        request: RetrievalRequest,
        *,
        request_id: UUID | None = None,
    ) -> RetrievalResponse:
        identifier = request_id or uuid4()
        started = self._monotonic()
        top_k = request.top_k or self._default_top_k
        selected_documents = set(request.filters.document_ids)
        available_documents = {
            document.document_id for document in self._runtime.manifest.documents
        }
        unknown = sorted(selected_documents - available_documents)
        if unknown:
            raise UnknownDocumentFilterError(
                f"document_id não pertence ao corpus: {', '.join(unknown)}"
            )

        embedding = await self._embed_with_retry(request.question, identifier)
        query = _normalize_query_vector(
            embedding,
            dimensions=self._runtime.manifest.embedding_dimensions,
        )
        total = self._runtime.manifest.chunk_count
        candidate_count = total if selected_documents else min(total, top_k)
        try:
            scores, positions = await asyncio.to_thread(
                _search_index,
                self._runtime.index,
                query,
                candidate_count,
            )
        except RuntimeError as error:
            raise RetrievalIntegrityError("FAISS falhou durante a busca") from error

        hits: list[RetrievalHit] = []
        seen_chunks: set[str] = set()
        for raw_score, raw_position in zip(scores[0], positions[0], strict=True):
            position = int(raw_position)
            score = float(raw_score)
            if position < 0 or position >= len(self._runtime.chunks):
                continue
            chunk = self._runtime.chunks[position]
            if selected_documents and chunk.document_id not in selected_documents:
                continue
            if score < self._min_score:
                break
            if chunk.chunk_id in seen_chunks:
                continue
            seen_chunks.add(chunk.chunk_id)
            hits.append(
                RetrievalHit(
                    rank=len(hits) + 1,
                    score=score,
                    vector_index=position,
                    chunk=chunk,
                )
            )
            if len(hits) == top_k:
                break

        duration_ms = round((self._monotonic() - started) * 1000)
        log_event(
            self._logger,
            logging.INFO,
            "retrieval_completed",
            request_id=str(identifier),
            corpus_version=self._runtime.manifest.corpus_version,
            index_version=self._runtime.manifest.index_version,
            requested_top_k=top_k,
            candidate_count=candidate_count,
            hit_count=len(hits),
            document_filter_count=len(selected_documents),
            duration_ms=duration_ms,
        )
        return RetrievalResponse(
            request_id=identifier,
            corpus_version=self._runtime.manifest.corpus_version,
            index_version=self._runtime.manifest.index_version,
            embedding_model=self._runtime.manifest.embedding_model,
            top_k=top_k,
            hits=tuple(hits),
            duration_ms=duration_ms,
        )

    async def _embed_with_retry(self, question: str, request_id: UUID) -> EmbeddingBatch:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await self._client.embed(
                    (question,),
                    task_type="RETRIEVAL_QUERY",
                )
            except EmbeddingTransientError:
                if attempt >= self._max_attempts:
                    raise
                delay = self._retry_base_seconds * (2 ** (attempt - 1))
                log_event(
                    self._logger,
                    logging.WARNING,
                    "retrieval_embedding_retry_scheduled",
                    request_id=str(request_id),
                    attempt=attempt,
                    delay_ms=round(delay * 1000),
                )
                await self._sleep(delay)
        raise AssertionError("loop de retry terminou sem resultado")


def _normalize_query_vector(batch: EmbeddingBatch, *, dimensions: int) -> np.ndarray:
    if len(batch.vectors) != 1:
        raise RetrievalIntegrityError("cliente retornou quantidade inválida de vetores")
    vector = batch.vectors[0]
    if vector.truncated:
        raise RetrievalIntegrityError("embedding da pergunta foi truncado")
    values = np.asarray(vector.values, dtype=np.float32)
    if values.shape != (dimensions,) or not bool(np.isfinite(values).all()):
        raise RetrievalIntegrityError("embedding da pergunta possui dimensão ou valor inválido")
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 0:
        raise RetrievalIntegrityError("embedding da pergunta possui norma inválida")
    return np.ascontiguousarray((values / norm).reshape(1, dimensions), dtype=np.float32)


def _search_index(index: Any, query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    scores, positions = index.search(query, top_k)
    return np.asarray(scores), np.asarray(positions)
