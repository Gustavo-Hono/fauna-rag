"""Schemas HTTP do Marco 7."""

from __future__ import annotations

import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fauna_rag_scraper.chunking.models import TextChunk

_DOCUMENT_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$"


class RetrievalFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_ids: tuple[
        Annotated[str, Field(pattern=_DOCUMENT_ID_PATTERN, max_length=128)], ...
    ] = ()

    @field_validator("document_ids")
    @classmethod
    def reject_duplicate_documents(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("document_ids contém duplicatas")
        return value


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: Annotated[str, Field(min_length=1, max_length=4000)]
    top_k: Annotated[int, Field(ge=1, le=100)] | None = None
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = re.sub(r"\s+", " ", value).strip()
        if not normalized:
            raise ValueError("question não pode ser vazia")
        return normalized


class RetrievalHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: Annotated[int, Field(ge=1)]
    score: Annotated[float, Field(ge=-1.00001, le=1.00001)]
    vector_index: Annotated[int, Field(ge=0)]
    chunk: TextChunk


class RetrievalResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: UUID
    corpus_version: str
    index_version: str
    embedding_model: str
    top_k: Annotated[int, Field(ge=1, le=100)]
    hits: tuple[RetrievalHit, ...]
    duration_ms: Annotated[int, Field(ge=0)]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "unavailable"]
    knowledge_index_loaded: bool
    query_embedding_configured: bool
    semantic_cache_loaded: Literal[False] = False
    corpus_version: str | None = None
    index_version: str | None = None
    knowledge_chunk_count: Annotated[int, Field(ge=0)] = 0
    error_code: str | None = None
