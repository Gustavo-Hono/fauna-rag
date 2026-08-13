from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import replace
from pathlib import Path

import pytest

from fauna_rag_api.retrieval.loader import KnowledgeIndexLoader
from fauna_rag_api.retrieval.service import (
    RetrievalIntegrityError,
    RetrievalService,
    UnknownDocumentFilterError,
)
from fauna_rag_api.schemas import RetrievalRequest
from fauna_rag_scraper.embeddings.client import (
    EmbeddingBatch,
    EmbeddingPermanentError,
    EmbeddingTaskType,
    EmbeddingTransientError,
    EmbeddingVector,
)
from fauna_rag_scraper.logging import configure_logging

from .helpers import MemoryArtifactStorage, publish_test_index


class FakeQueryClient:
    model = "text-multilingual-embedding-002"
    dimensions = 3

    def __init__(self, outcomes: list[EmbeddingBatch | Exception] | None = None) -> None:
        self.outcomes = outcomes or [_batch((1.0, 0.0, 0.0))]
        self.calls: list[tuple[tuple[str, ...], str | None, EmbeddingTaskType]] = []

    async def embed(
        self,
        texts: tuple[str, ...],
        *,
        title: str | None = None,
        task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
    ) -> EmbeddingBatch:
        self.calls.append((texts, title, task_type))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class StatelessQueryClient:
    model = "text-multilingual-embedding-002"
    dimensions = 3

    def __init__(self) -> None:
        self.calls = 0

    async def embed(
        self,
        texts: tuple[str, ...],
        *,
        title: str | None = None,
        task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
    ) -> EmbeddingBatch:
        assert title is None and task_type == "RETRIEVAL_QUERY"
        self.calls += 1
        if "lobo" in texts[0]:
            return _batch((0.0, 1.0, 0.0))
        return _batch((1.0, 0.0, 0.0))


class CancelledQueryClient(StatelessQueryClient):
    async def embed(
        self,
        texts: tuple[str, ...],
        *,
        title: str | None = None,
        task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
    ) -> EmbeddingBatch:
        del texts, title, task_type
        self.calls += 1
        raise asyncio.CancelledError


def _batch(
    values: tuple[float, ...],
    *,
    truncated: bool = False,
) -> EmbeddingBatch:
    return EmbeddingBatch(
        vectors=(EmbeddingVector(values, token_count=3, truncated=truncated),),
        input_character_count=10,
    )


def _runtime(tmp_path: Path, **kwargs):
    storage = MemoryArtifactStorage()
    publish_test_index(tmp_path, storage, **kwargs)
    loader = KnowledgeIndexLoader(
        storage=storage,
        cache_directory=tmp_path / "cache",
        storage_prefix="indexes/knowledge",
        logger=configure_logging("CRITICAL"),
    )
    return asyncio.run(loader.load())


def _service(
    tmp_path: Path,
    *,
    client: FakeQueryClient | CancelledQueryClient | None = None,
    default_top_k: int = 2,
    min_score: float = 0.0,
    max_attempts: int = 3,
    retry_base_seconds: float = 0.0,
    sleep=asyncio.sleep,
    **runtime_kwargs,
) -> tuple[RetrievalService, FakeQueryClient | CancelledQueryClient]:
    resolved_client = client or FakeQueryClient()
    service = RetrievalService(
        runtime=_runtime(tmp_path, **runtime_kwargs),
        embedding_client=resolved_client,
        default_top_k=default_top_k,
        min_score=min_score,
        max_attempts=max_attempts,
        retry_base_seconds=retry_base_seconds,
        logger=configure_logging("CRITICAL"),
        sleep=sleep,
    )
    return service, resolved_client


def test_returns_exact_cosine_ranking_with_citable_chunks(tmp_path: Path) -> None:
    service, client = _service(tmp_path)

    result = asyncio.run(service.search(RetrievalRequest(question="  ameaças\n à onça  ", top_k=3)))

    assert [hit.vector_index for hit in result.hits] == [0, 2, 1]
    assert [hit.rank for hit in result.hits] == [1, 2, 3]
    assert result.hits[0].score == pytest.approx(1.0)
    assert result.hits[1].score == pytest.approx(1 / math.sqrt(2))
    assert result.hits[0].chunk.page_start == 1
    assert result.hits[0].chunk.scientific_names == ("Panthera onca",)
    assert client.calls == [
        (("ameaças à onça",), None, "RETRIEVAL_QUERY"),
    ]


def test_query_vector_magnitude_does_not_change_scores(tmp_path: Path) -> None:
    first, _client = _service(
        tmp_path / "first",
        client=FakeQueryClient([_batch((1.0, 0.0, 0.0))]),
    )
    second, _client = _service(
        tmp_path / "second",
        client=FakeQueryClient([_batch((100.0, 0.0, 0.0))]),
    )

    first_result = asyncio.run(first.search(RetrievalRequest(question="pergunta")))
    second_result = asyncio.run(second.search(RetrievalRequest(question="pergunta")))

    assert [item.score for item in first_result.hits] == pytest.approx(
        [item.score for item in second_result.hits]
    )


def test_applies_minimum_score_and_request_top_k(tmp_path: Path) -> None:
    service, _client = _service(tmp_path, default_top_k=3, min_score=0.8)

    result = asyncio.run(service.search(RetrievalRequest(question="pergunta", top_k=2)))

    assert result.top_k == 2
    assert len(result.hits) == 1
    assert result.hits[0].score == pytest.approx(1.0)


def test_document_filter_searches_beyond_global_top_k(tmp_path: Path) -> None:
    documents = (
        (
            "fonte-aaaaaaaaaaaaaaaa",
            ("documento A",),
            ((1.0, 1.0, 0.0),),
        ),
        (
            "fonte-bbbbbbbbbbbbbbbb",
            ("documento B",),
            ((0.0, 1.0, 0.0),),
        ),
    )
    service, _client = _service(
        tmp_path,
        client=FakeQueryClient([_batch((0.0, 1.0, 0.0))]),
        default_top_k=1,
        documents=documents,
    )

    result = asyncio.run(
        service.search(
            RetrievalRequest.model_validate(
                {
                    "question": "pergunta",
                    "filters": {"document_ids": ["fonte-aaaaaaaaaaaaaaaa"]},
                }
            )
        )
    )

    assert len(result.hits) == 1
    assert result.hits[0].chunk.document_id == "fonte-aaaaaaaaaaaaaaaa"
    assert result.hits[0].score == pytest.approx(1 / math.sqrt(2))


def test_unknown_document_filter_fails_before_embedding(tmp_path: Path) -> None:
    service, client = _service(tmp_path)
    request = RetrievalRequest.model_validate(
        {
            "question": "pergunta",
            "filters": {"document_ids": ["fonte-inexistente"]},
        }
    )

    with pytest.raises(UnknownDocumentFilterError, match="não pertence"):
        asyncio.run(service.search(request))

    assert client.calls == []


def test_retries_only_transient_embedding_failures(tmp_path: Path) -> None:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    client = FakeQueryClient(
        [
            EmbeddingTransientError("temporary"),
            EmbeddingTransientError("temporary"),
            _batch((1.0, 0.0, 0.0)),
        ]
    )
    service, _client = _service(
        tmp_path,
        client=client,
        retry_base_seconds=0.5,
        sleep=sleep,
    )

    result = asyncio.run(service.search(RetrievalRequest(question="pergunta")))

    assert result.hits
    assert len(client.calls) == 3
    assert delays == [0.5, 1.0]


def test_permanent_embedding_failure_is_not_retried(tmp_path: Path) -> None:
    client = FakeQueryClient([EmbeddingPermanentError("permanent")])
    service, _client = _service(tmp_path, client=client)

    with pytest.raises(EmbeddingPermanentError):
        asyncio.run(service.search(RetrievalRequest(question="pergunta")))

    assert len(client.calls) == 1


def test_exhausted_transient_failure_is_propagated(tmp_path: Path) -> None:
    client = FakeQueryClient([EmbeddingTransientError("one"), EmbeddingTransientError("two")])
    service, _client = _service(tmp_path, client=client, max_attempts=2)

    with pytest.raises(EmbeddingTransientError):
        asyncio.run(service.search(RetrievalRequest(question="pergunta")))

    assert len(client.calls) == 2


@pytest.mark.parametrize(
    ("batch", "message"),
    [
        (EmbeddingBatch((), 0), "quantidade"),
        (_batch((1.0, 0.0), truncated=False), "dimensão"),
        (_batch((0.0, 0.0, 0.0)), "norma"),
        (_batch((float("nan"), 0.0, 0.0)), "dimensão ou valor"),
        (_batch((1.0, 0.0, 0.0), truncated=True), "truncado"),
    ],
)
def test_rejects_invalid_query_embedding(
    tmp_path: Path,
    batch: EmbeddingBatch,
    message: str,
) -> None:
    service, _client = _service(tmp_path, client=FakeQueryClient([batch]))

    with pytest.raises(RetrievalIntegrityError, match=message):
        asyncio.run(service.search(RetrievalRequest(question="pergunta")))


@pytest.mark.parametrize(
    ("model", "dimensions", "message"),
    [
        ("outro-modelo", 3, "modelo"),
        ("text-multilingual-embedding-002", 2, "dimensão"),
    ],
)
def test_rejects_client_incompatible_with_index(
    tmp_path: Path,
    model: str,
    dimensions: int,
    message: str,
) -> None:
    runtime = _runtime(tmp_path)
    client = FakeQueryClient()
    client.model = model
    client.dimensions = dimensions

    with pytest.raises(RetrievalIntegrityError, match=message):
        RetrievalService(
            runtime=runtime,
            embedding_client=client,
            default_top_k=2,
            min_score=0,
            max_attempts=3,
            retry_base_seconds=0,
            logger=configure_logging("CRITICAL"),
        )


@pytest.mark.parametrize(
    ("default_top_k", "min_score", "max_attempts", "retry_base_seconds"),
    [
        (0, 0.0, 3, 0.0),
        (2, -1.1, 3, 0.0),
        (2, 1.1, 3, 0.0),
        (2, 0.0, 0, 0.0),
        (2, 0.0, 3, -1.0),
    ],
)
def test_rejects_invalid_service_configuration(
    tmp_path: Path,
    default_top_k: int,
    min_score: float,
    max_attempts: int,
    retry_base_seconds: float,
) -> None:
    with pytest.raises(RetrievalIntegrityError):
        RetrievalService(
            runtime=_runtime(tmp_path),
            embedding_client=FakeQueryClient(),
            default_top_k=default_top_k,
            min_score=min_score,
            max_attempts=max_attempts,
            retry_base_seconds=retry_base_seconds,
            logger=configure_logging("CRITICAL"),
        )


def test_default_top_k_is_used_and_capped_by_corpus_size(tmp_path: Path) -> None:
    service, _client = _service(tmp_path, default_top_k=20, min_score=-1.0)

    result = asyncio.run(service.search(RetrievalRequest(question="pergunta")))

    assert result.top_k == 20
    assert len(result.hits) == 3
    assert all(hit.rank == index + 1 for index, hit in enumerate(result.hits))


def test_threshold_can_return_no_evidence(tmp_path: Path) -> None:
    service, _client = _service(
        tmp_path,
        client=FakeQueryClient([_batch((-1.0, 0.0, 0.0))]),
        min_score=0.1,
    )

    result = asyncio.run(service.search(RetrievalRequest(question="fora do corpus")))

    assert result.hits == ()


def test_multiple_document_filters_preserve_global_score_order(tmp_path: Path) -> None:
    documents = (
        ("fonte-aaaaaaaaaaaaaaaa", ("documento A",), ((1.0, 0.0, 0.0),)),
        ("fonte-bbbbbbbbbbbbbbbb", ("documento B",), ((0.8, 0.2, 0.0),)),
        ("fonte-cccccccccccccccc", ("documento C",), ((0.0, 1.0, 0.0),)),
    )
    service, _client = _service(
        tmp_path,
        default_top_k=3,
        documents=documents,
    )
    request = RetrievalRequest.model_validate(
        {
            "question": "pergunta",
            "filters": {"document_ids": ["fonte-bbbbbbbbbbbbbbbb", "fonte-cccccccccccccccc"]},
        }
    )

    result = asyncio.run(service.search(request))

    assert [hit.chunk.document_id for hit in result.hits] == [
        "fonte-bbbbbbbbbbbbbbbb",
        "fonte-cccccccccccccccc",
    ]
    assert [hit.rank for hit in result.hits] == [1, 2]


def test_concurrent_searches_do_not_mix_queries_or_mutate_loaded_index(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    client = StatelessQueryClient()
    service = RetrievalService(
        runtime=runtime,
        embedding_client=client,
        default_top_k=1,
        min_score=-1,
        max_attempts=1,
        retry_base_seconds=0,
        logger=configure_logging("CRITICAL"),
    )

    async def search_many():
        questions = tuple("lobo" if index % 2 else "onça" for index in range(30))
        results = await asyncio.gather(
            *(service.search(RetrievalRequest(question=question)) for question in questions)
        )
        return questions, results

    questions, results = asyncio.run(search_many())

    assert client.calls == 30
    assert int(runtime.index.ntotal) == 3
    assert all(len(result.hits) == 1 for result in results)
    for question, result in zip(questions, results, strict=True):
        expected_position = 1 if question == "lobo" else 0
        assert result.hits[0].vector_index == expected_position


def test_cancellation_propagates_without_retry_or_faiss_search(tmp_path: Path) -> None:
    client = CancelledQueryClient()
    service, _client = _service(tmp_path, client=client, max_attempts=3)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(service.search(RetrievalRequest(question="pergunta")))

    assert client.calls == 1


def test_faiss_runtime_failure_becomes_controlled_integrity_error(tmp_path: Path) -> None:
    class BrokenIndex:
        def search(self, *_args):
            raise RuntimeError("sensitive faiss detail")

    runtime = replace(_runtime(tmp_path), index=BrokenIndex())
    service = RetrievalService(
        runtime=runtime,
        embedding_client=FakeQueryClient(),
        default_top_k=2,
        min_score=0,
        max_attempts=1,
        retry_base_seconds=0,
        logger=configure_logging("CRITICAL"),
    )

    with pytest.raises(RetrievalIntegrityError, match="FAISS falhou"):
        asyncio.run(service.search(RetrievalRequest(question="pergunta")))


def test_structured_logs_exclude_question_and_chunk_text(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    stream: list[str] = []

    class ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            stream.append(json.dumps(getattr(record, "fields", {}), ensure_ascii=False))

    logger = logging.getLogger("retrieval-redaction-test")
    logger.handlers.clear()
    logger.addHandler(ListHandler())
    logger.setLevel(logging.INFO)
    logger.propagate = False
    service = RetrievalService(
        runtime=runtime,
        embedding_client=FakeQueryClient(),
        default_top_k=1,
        min_score=0,
        max_attempts=1,
        retry_base_seconds=0,
        logger=logger,
    )

    asyncio.run(service.search(RetrievalRequest(question="PERGUNTA-SECRETA")))

    serialized = "\n".join(stream)
    assert "PERGUNTA-SECRETA" not in serialized
    assert all(chunk.text not in serialized for chunk in runtime.chunks)
    assert runtime.manifest.corpus_version in serialized
