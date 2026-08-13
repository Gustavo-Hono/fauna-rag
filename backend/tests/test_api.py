from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from fauna_rag_api.config import ApiSettings
from fauna_rag_api.main import create_app
from fauna_rag_scraper.embeddings.client import (
    EmbeddingBatch,
    EmbeddingPermanentError,
    EmbeddingTaskType,
    EmbeddingTransientError,
    EmbeddingVector,
)

from .helpers import MemoryArtifactStorage, publish_test_index


class ApiQueryClient:
    model = "text-multilingual-embedding-002"
    dimensions = 3

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0

    async def embed(
        self,
        texts: tuple[str, ...],
        *,
        title: str | None = None,
        task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
    ) -> EmbeddingBatch:
        assert texts and title is None and task_type == "RETRIEVAL_QUERY"
        self.calls += 1
        if self.error is not None:
            raise self.error
        return EmbeddingBatch(
            (EmbeddingVector((1.0, 0.0, 0.0), 3, False),),
            len(texts[0]),
        )


def _settings(tmp_path: Path) -> ApiSettings:
    return ApiSettings.model_construct(
        log_level="CRITICAL",
        storage_knowledge_index_prefix="indexes/knowledge",
        retrieval_cache_directory=tmp_path / "retrieval-cache",
        retrieval_top_k=2,
        min_retrieval_score=0.0,
        embedding_max_attempts=2,
        embedding_retry_base_seconds=0.0,
        embedding_request_timeout_seconds=5.0,
        vertex_ai_location="us-central1",
    )


def test_health_and_retrieval_endpoint_use_loaded_index(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    query_client = ApiQueryClient()
    app = create_app(
        settings=_settings(tmp_path),
        storage=storage,
        embedding_client=query_client,
    )

    with TestClient(app) as client:
        health = client.get("/health")
        response = client.post(
            "/api/retrieval/search",
            json={"question": "Quais são as ameaças?", "top_k": 2},
        )

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "knowledge_index_loaded": True,
        "query_embedding_configured": True,
        "semantic_cache_loaded": False,
        "corpus_version": published.manifest.corpus_version,
        "index_version": "knowledge-v1",
        "knowledge_chunk_count": 3,
        "error_code": None,
    }
    assert response.status_code == 200
    payload = response.json()
    assert response.headers["X-Request-ID"] == payload["request_id"]
    assert payload["corpus_version"] == published.manifest.corpus_version
    assert payload["embedding_model"] == "text-multilingual-embedding-002"
    assert payload["top_k"] == 2
    assert [hit["vector_index"] for hit in payload["hits"]] == [0, 2]
    assert payload["hits"][0]["chunk"]["text"] == "ameaças à onça-pintada"
    assert query_client.calls == 1


def test_health_is_unavailable_until_valid_index_and_query_client_exist(
    tmp_path: Path,
) -> None:
    app = create_app(
        settings=_settings(tmp_path),
        storage=MemoryArtifactStorage(),
        embedding_client=ApiQueryClient(),
    )

    with TestClient(app) as client:
        health = client.get("/health")
        search = client.post("/api/retrieval/search", json={"question": "pergunta"})

    assert health.status_code == 503
    assert health.json()["status"] == "unavailable"
    assert health.json()["knowledge_index_loaded"] is False
    assert health.json()["error_code"] == "KnowledgeLoadError"
    assert search.status_code == 503


def test_health_exposes_loaded_index_when_query_client_is_incompatible(
    tmp_path: Path,
) -> None:
    storage = MemoryArtifactStorage()
    published = publish_test_index(tmp_path, storage)
    incompatible = ApiQueryClient()
    incompatible.dimensions = 2
    app = create_app(
        settings=_settings(tmp_path),
        storage=storage,
        embedding_client=incompatible,
    )

    with TestClient(app) as client:
        health = client.get("/health")

    assert health.status_code == 503
    assert health.json()["knowledge_index_loaded"] is True
    assert health.json()["query_embedding_configured"] is False
    assert health.json()["corpus_version"] == published.manifest.corpus_version
    assert health.json()["error_code"] == "RetrievalIntegrityError"


def test_endpoint_validates_request_and_unknown_filters(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    publish_test_index(tmp_path, storage)
    query_client = ApiQueryClient()
    app = create_app(
        settings=_settings(tmp_path),
        storage=storage,
        embedding_client=query_client,
    )

    with TestClient(app) as client:
        empty = client.post("/api/retrieval/search", json={"question": "  "})
        extra = client.post(
            "/api/retrieval/search",
            json={"question": "pergunta", "unknown": True},
        )
        unknown = client.post(
            "/api/retrieval/search",
            json={
                "question": "pergunta",
                "filters": {"document_ids": ["fonte-inexistente"]},
            },
        )

    assert empty.status_code == 422
    assert extra.status_code == 422
    assert unknown.status_code == 422
    assert "não pertence" in unknown.json()["detail"]
    assert query_client.calls == 0


def test_endpoint_maps_transient_and_permanent_vertex_failures(tmp_path: Path) -> None:
    for error, expected_status in (
        (EmbeddingTransientError("temporary"), 503),
        (EmbeddingPermanentError("permanent"), 502),
    ):
        case = tmp_path / str(expected_status)
        storage = MemoryArtifactStorage()
        publish_test_index(case, storage)
        app = create_app(
            settings=_settings(case),
            storage=storage,
            embedding_client=ApiQueryClient(error),
        )
        with TestClient(app) as client:
            response = client.post(
                "/api/retrieval/search",
                json={"question": "pergunta"},
            )
        assert response.status_code == expected_status
        assert "temporary" not in response.text
        assert "permanent" not in response.text


def test_openapi_exposes_only_marco_7_public_operations(tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path), storage=MemoryArtifactStorage())

    schema = app.openapi()

    assert set(schema["paths"]) == {"/health", "/api/retrieval/search"}
    assert "RetrievalRequest" in schema["components"]["schemas"]
    assert "RetrievalResponse" in schema["components"]["schemas"]


def test_every_http_response_has_a_unique_request_id(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    publish_test_index(tmp_path, storage)
    app = create_app(
        settings=_settings(tmp_path),
        storage=storage,
        embedding_client=ApiQueryClient(),
    )

    with TestClient(app) as client:
        responses = (
            client.get("/health"),
            client.post("/api/retrieval/search", json={"question": "pergunta"}),
            client.post("/api/retrieval/search", json={"question": " "}),
            client.get("/rota-inexistente"),
            client.get("/api/retrieval/search"),
        )

    request_ids = [response.headers.get("X-Request-ID") for response in responses]
    assert [response.status_code for response in responses] == [200, 200, 422, 404, 405]
    assert all(request_ids)
    assert len(set(request_ids)) == len(request_ids)


def test_error_responses_keep_request_id_and_hide_internal_details(tmp_path: Path) -> None:
    for error, expected_status in (
        (EmbeddingTransientError("SECRET-TRANSIENT"), 503),
        (EmbeddingPermanentError("SECRET-PERMANENT"), 502),
    ):
        case = tmp_path / str(expected_status)
        storage = MemoryArtifactStorage()
        publish_test_index(case, storage)
        app = create_app(
            settings=_settings(case),
            storage=storage,
            embedding_client=ApiQueryClient(error),
        )
        with TestClient(app) as client:
            response = client.post(
                "/api/retrieval/search",
                json={"question": "PERGUNTA-SECRETA"},
            )

        assert response.status_code == expected_status
        assert response.headers["X-Request-ID"]
        assert "SECRET" not in response.text
        assert "PERGUNTA-SECRETA" not in response.text


def test_integrity_failure_returns_controlled_500_with_request_id(tmp_path: Path) -> None:
    class InvalidVectorClient(ApiQueryClient):
        async def embed(
            self,
            texts: tuple[str, ...],
            *,
            title: str | None = None,
            task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
        ) -> EmbeddingBatch:
            del texts, title, task_type
            return EmbeddingBatch(
                (EmbeddingVector((0.0, 0.0, 0.0), 1, False),),
                1,
            )

    storage = MemoryArtifactStorage()
    publish_test_index(tmp_path, storage)
    app = create_app(
        settings=_settings(tmp_path),
        storage=storage,
        embedding_client=InvalidVectorClient(),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/retrieval/search",
            json={"question": "PERGUNTA-SECRETA"},
        )

    assert response.status_code == 500
    assert response.headers["X-Request-ID"]
    assert response.json() == {"detail": "resultado de retrieval inválido"}
    assert "PERGUNTA-SECRETA" not in response.text


def test_lifespan_loads_index_once_for_many_requests(tmp_path: Path) -> None:
    storage = MemoryArtifactStorage()
    publish_test_index(tmp_path, storage)
    query_client = ApiQueryClient()
    app = create_app(
        settings=_settings(tmp_path),
        storage=storage,
        embedding_client=query_client,
    )

    with TestClient(app) as client:
        for _ in range(5):
            assert client.get("/health").status_code == 200
        for _ in range(5):
            assert (
                client.post(
                    "/api/retrieval/search",
                    json={"question": "pergunta"},
                ).status_code
                == 200
            )

    assert storage.download_count == 3
    assert query_client.calls == 5


def test_degraded_health_also_has_request_id_and_never_calls_embedding(
    tmp_path: Path,
) -> None:
    query_client = ApiQueryClient()
    app = create_app(
        settings=_settings(tmp_path),
        storage=MemoryArtifactStorage(),
        embedding_client=query_client,
    )

    with TestClient(app) as client:
        responses = [client.get("/health") for _ in range(3)]

    assert all(response.status_code == 503 for response in responses)
    assert all(response.headers["X-Request-ID"] for response in responses)
    assert query_client.calls == 0
