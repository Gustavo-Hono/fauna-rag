"""Aplicação FastAPI do Marco 7."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import cast
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response, status

from fauna_rag_api.config import ApiSettings
from fauna_rag_api.logging import configure_api_logging
from fauna_rag_api.retrieval.loader import KnowledgeIndexLoader
from fauna_rag_api.retrieval.service import (
    QueryEmbeddingClient,
    RetrievalIntegrityError,
    RetrievalService,
    UnknownDocumentFilterError,
)
from fauna_rag_api.schemas import HealthResponse, RetrievalRequest, RetrievalResponse
from fauna_rag_scraper.embeddings.client import (
    EmbeddingPermanentError,
    EmbeddingTransientError,
    VertexEmbeddingClient,
)
from fauna_rag_scraper.logging import log_event
from fauna_rag_scraper.storage.base import ExtractionArtifactStorage
from fauna_rag_scraper.storage.factory import create_artifact_storage


def create_app(
    *,
    settings: ApiSettings | None = None,
    storage: ExtractionArtifactStorage | None = None,
    embedding_client: QueryEmbeddingClient | None = None,
) -> FastAPI:
    resolved = settings or ApiSettings()
    logger = configure_api_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.retrieval_service = None
        app.state.knowledge_loader = None
        app.state.startup_error_code = None
        try:
            artifact_storage = storage or create_artifact_storage(resolved)
            loader = KnowledgeIndexLoader(
                storage=artifact_storage,
                cache_directory=resolved.retrieval_cache_directory,
                storage_prefix=resolved.storage_knowledge_index_prefix,
                logger=logger,
            )
            app.state.knowledge_loader = loader
            runtime = await loader.load()
            client = embedding_client or VertexEmbeddingClient(
                project=resolved.require_query_embedding_project(),
                location=resolved.vertex_ai_location,
                model=runtime.manifest.embedding_model,
                dimensions=runtime.manifest.embedding_dimensions,
                timeout_seconds=resolved.embedding_request_timeout_seconds,
            )
            app.state.retrieval_service = RetrievalService(
                runtime=runtime,
                embedding_client=client,
                default_top_k=resolved.retrieval_top_k,
                min_score=resolved.min_retrieval_score,
                max_attempts=resolved.embedding_max_attempts,
                retry_base_seconds=resolved.embedding_retry_base_seconds,
                logger=logger,
            )
            log_event(
                logger,
                logging.INFO,
                "api_ready",
                corpus_version=runtime.manifest.corpus_version,
                index_version=runtime.manifest.index_version,
                knowledge_chunk_count=runtime.manifest.chunk_count,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            app.state.startup_error_code = type(error).__name__
            log_event(
                logger,
                logging.ERROR,
                "api_startup_failed",
                error_code=type(error).__name__,
            )
        yield

    app = FastAPI(
        title="FaunaRAG Brasil API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        request_id = uuid4()
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = str(request_id)
        return response

    @app.get("/health", response_model=HealthResponse)
    async def health(response: Response) -> HealthResponse:
        loader = cast(KnowledgeIndexLoader | None, app.state.knowledge_loader)
        service = cast(RetrievalService | None, app.state.retrieval_service)
        runtime = loader.runtime if loader is not None else None
        ready = runtime is not None and service is not None
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="ok" if ready else "unavailable",
            knowledge_index_loaded=runtime is not None,
            query_embedding_configured=service is not None,
            corpus_version=runtime.manifest.corpus_version if runtime is not None else None,
            index_version=runtime.manifest.index_version if runtime is not None else None,
            knowledge_chunk_count=runtime.manifest.chunk_count if runtime is not None else 0,
            error_code=cast(str | None, app.state.startup_error_code),
        )

    @app.post("/api/retrieval/search", response_model=RetrievalResponse)
    async def retrieval_search(
        payload: RetrievalRequest,
        request: Request,
    ) -> RetrievalResponse:
        service = cast(RetrievalService | None, app.state.retrieval_service)
        if service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="índice de conhecimento indisponível",
            )
        request_id = request.state.request_id
        try:
            return await service.search(payload, request_id=request_id)
        except UnknownDocumentFilterError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(error),
            ) from error
        except EmbeddingTransientError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="embedding de consulta temporariamente indisponível",
            ) from error
        except EmbeddingPermanentError as error:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="provedor rejeitou o embedding da consulta",
            ) from error
        except RetrievalIntegrityError as error:
            log_event(
                logger,
                logging.ERROR,
                "retrieval_failed",
                request_id=str(request_id),
                error_code=type(error).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="resultado de retrieval inválido",
            ) from error

    return app


app = create_app()


def run() -> None:
    settings = ApiSettings()
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
