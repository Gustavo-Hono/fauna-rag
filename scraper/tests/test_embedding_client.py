from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import fauna_rag_scraper.embeddings.client as embedding_client
from fauna_rag_scraper.embeddings.client import (
    EmbeddingPermanentError,
    EmbeddingTransientError,
    GoogleAuthTokenProvider,
    VertexEmbeddingClient,
)


class TokenProvider:
    async def authorization_header(self, url: str) -> str:
        assert url.startswith("https://us-central1-aiplatform.googleapis.com/")
        return "Bearer test-token"


class RecordingTokenProvider:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[str] = []

    async def authorization_header(self, url: str) -> str:
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        return "Bearer recorded"


def _client(
    handler: httpx.AsyncBaseTransport, *, model: str = "text-multilingual-embedding-002"
) -> VertexEmbeddingClient:
    return VertexEmbeddingClient(
        project="projeto-teste",
        location="us-central1",
        model=model,
        dimensions=3,
        timeout_seconds=5,
        token_provider=TokenProvider(),
        transport=handler,
    )


def test_sends_vertex_contract_and_parses_ordered_batch() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "predictions": [
                    {
                        "embeddings": {
                            "values": [0.1, 0.2, 0.3],
                            "statistics": {"token_count": 2, "truncated": False},
                        }
                    },
                    {
                        "embeddings": {
                            "values": [0.4, 0.5, 0.6],
                            "statistics": {"tokenCount": 3, "truncated": False},
                        }
                    },
                ]
            },
            request=request,
        )

    result = asyncio.run(
        _client(httpx.MockTransport(handler)).embed(
            ("primeiro texto", "segundo texto"),
            title="Livro Vermelho",
        )
    )

    assert len(requests) == 1
    assert requests[0].headers["authorization"] == "Bearer test-token"
    payload = json.loads(requests[0].content)
    assert payload == {
        "instances": [
            {
                "content": "primeiro texto",
                "task_type": "RETRIEVAL_DOCUMENT",
                "title": "Livro Vermelho",
            },
            {
                "content": "segundo texto",
                "task_type": "RETRIEVAL_DOCUMENT",
                "title": "Livro Vermelho",
            },
        ],
        "parameters": {"autoTruncate": False, "outputDimensionality": 3},
    }
    assert result.vectors[0].values == (0.1, 0.2, 0.3)
    assert result.vectors[1].token_count == 3
    assert result.input_character_count == len("primeiro texto") + len("segundo texto")


def test_sends_retrieval_query_without_document_title() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "predictions": [
                    {
                        "embeddings": {
                            "values": [0.1, 0.2, 0.3],
                            "statistics": {"token_count": 4, "truncated": False},
                        }
                    }
                ]
            },
            request=request,
        )

    result = asyncio.run(
        _client(httpx.MockTransport(handler)).embed(
            ("Quais são as ameaças à onça-pintada?",),
            task_type="RETRIEVAL_QUERY",
        )
    )

    assert json.loads(requests[0].content)["instances"] == [
        {
            "content": "Quais são as ameaças à onça-pintada?",
            "task_type": "RETRIEVAL_QUERY",
        }
    ]
    assert result.vectors[0].token_count == 4


def test_retrieval_query_rejects_document_title_before_authentication() -> None:
    provider = RecordingTokenProvider()
    client = VertexEmbeddingClient(
        project="projeto-teste",
        location="us-central1",
        model="text-multilingual-embedding-002",
        dimensions=3,
        timeout_seconds=5,
        token_provider=provider,
        transport=httpx.MockTransport(lambda _request: pytest.fail("request inesperada")),
    )

    with pytest.raises(EmbeddingPermanentError, match="não aceita título"):
        asyncio.run(
            client.embed(
                ("pergunta",),
                title="Título indevido",
                task_type="RETRIEVAL_QUERY",
            )
        )

    assert provider.calls == []


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (429, EmbeddingTransientError),
        (408, EmbeddingTransientError),
        (500, EmbeddingTransientError),
        (502, EmbeddingTransientError),
        (503, EmbeddingTransientError),
        (504, EmbeddingTransientError),
        (400, EmbeddingPermanentError),
        (401, EmbeddingPermanentError),
    ],
)
def test_classifies_only_transient_http_failures(
    status: int,
    error: type[Exception],
) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(status, request=request))

    with pytest.raises(error):
        asyncio.run(_client(transport).embed(("texto",), title="Documento"))


def test_rejects_invalid_response_and_gemini_batch_larger_than_one() -> None:
    invalid = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "predictions": [
                    {
                        "embeddings": {
                            "values": [0.1, 0.2],
                            "statistics": {"token_count": 1, "truncated": False},
                        }
                    }
                ]
            },
            request=request,
        )
    )
    with pytest.raises(EmbeddingPermanentError, match="dimensão"):
        asyncio.run(_client(invalid).embed(("texto",), title="Documento"))

    gemini = _client(invalid, model="gemini-embedding-001")
    assert gemini.max_batch_size == 1
    with pytest.raises(EmbeddingPermanentError, match="batch"):
        asyncio.run(gemini.embed(("um", "dois"), title="Documento"))


def test_adc_is_resolved_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        embedding_client.google.auth,
        "default",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("ADC must stay lazy")),
    )

    client = VertexEmbeddingClient(
        project="projeto-teste",
        location="us-central1",
        model="text-multilingual-embedding-002",
        dimensions=3,
        timeout_seconds=5,
    )

    assert client.model == "text-multilingual-embedding-002"


@pytest.mark.parametrize("texts", [(), ("",), ("ok", "", "ok")])
def test_rejects_empty_or_oversized_input_before_authentication(
    texts: tuple[str, ...],
) -> None:
    provider = RecordingTokenProvider()
    client = VertexEmbeddingClient(
        project="projeto-teste",
        location="us-central1",
        model="gemini-embedding-001" if len(texts) > 1 else "text-multilingual-embedding-002",
        dimensions=3,
        timeout_seconds=5,
        token_provider=provider,
        transport=httpx.MockTransport(lambda _request: pytest.fail("request inesperada")),
    )

    with pytest.raises(EmbeddingPermanentError, match=r"batch|vazio"):
        asyncio.run(client.embed(texts, title="Documento"))

    assert provider.calls == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ([], "objeto"),
        ({}, "quantidade"),
        ({"predictions": []}, "quantidade"),
        ({"predictions": [None]}, "predição"),
        ({"predictions": [{"embeddings": {}}]}, "dimensão"),
        (
            {"predictions": [{"embeddings": {"values": [0.1, 0.2, 0.3], "statistics": None}}]},
            "estatísticas",
        ),
        (
            {
                "predictions": [
                    {
                        "embeddings": {
                            "values": [True, 0.2, 0.3],
                            "statistics": {"token_count": 1, "truncated": False},
                        }
                    }
                ]
            },
            "não numérico",
        ),
        (
            {
                "predictions": [
                    {
                        "embeddings": {
                            "values": [0.1, 0.2, 0.3],
                            "statistics": {"token_count": -1, "truncated": False},
                        }
                    }
                ]
            },
            "token_count",
        ),
        (
            {
                "predictions": [
                    {
                        "embeddings": {
                            "values": [0.1, 0.2, 0.3],
                            "statistics": {"token_count": 1.5, "truncated": False},
                        }
                    }
                ]
            },
            "token_count",
        ),
        (
            {
                "predictions": [
                    {
                        "embeddings": {
                            "values": [0.1, 0.2, 0.3],
                            "statistics": {"token_count": 1, "truncated": "false"},
                        }
                    }
                ]
            },
            "truncamento",
        ),
    ],
)
def test_rejects_malformed_vertex_payloads(body: object, message: str) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body, request=request))

    with pytest.raises(EmbeddingPermanentError, match=message):
        asyncio.run(_client(transport).embed(("texto",), title="Documento"))


def test_rejects_invalid_json_non_finite_vector_and_boolean_token_count() -> None:
    invalid_json = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"{", request=request)
    )
    with pytest.raises(EmbeddingPermanentError, match="JSON inválido"):
        asyncio.run(_client(invalid_json).embed(("texto",), title="Documento"))

    non_finite = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=(
                b'{"predictions":[{"embeddings":{"values":[1e999,0.2,0.3],'
                b'"statistics":{"token_count":1,"truncated":false}}}]}'
            ),
            headers={"content-type": "application/json"},
            request=request,
        )
    )
    with pytest.raises(EmbeddingPermanentError, match="não finito"):
        asyncio.run(_client(non_finite).embed(("texto",), title="Documento"))

    boolean_count = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "predictions": [
                    {
                        "embeddings": {
                            "values": [0.1, 0.2, 0.3],
                            "statistics": {"token_count": True, "truncated": False},
                        }
                    }
                ]
            },
            request=request,
        )
    )
    with pytest.raises(EmbeddingPermanentError, match="token_count"):
        asyncio.run(_client(boolean_count).embed(("texto",), title="Documento"))


@pytest.mark.parametrize("error_type", [httpx.ReadTimeout, httpx.ConnectError])
def test_classifies_timeout_and_transport_errors_as_transient(
    error_type: type[httpx.TransportError],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error_type("falha", request=request)

    with pytest.raises(EmbeddingTransientError, match="transitória"):
        asyncio.run(_client(httpx.MockTransport(handler)).embed(("texto",), title="Documento"))


def test_authentication_error_classification_is_preserved_or_wrapped() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(500, request=request))
    transient_provider = RecordingTokenProvider(EmbeddingTransientError("ADC temporário"))
    transient_client = VertexEmbeddingClient(
        project="projeto-teste",
        location="us-central1",
        model="text-multilingual-embedding-002",
        dimensions=3,
        timeout_seconds=5,
        token_provider=transient_provider,
        transport=transport,
    )
    with pytest.raises(EmbeddingTransientError, match="ADC temporário"):
        asyncio.run(transient_client.embed(("texto",), title="Documento"))

    unknown_provider = RecordingTokenProvider(ValueError("segredo"))
    unknown_client = VertexEmbeddingClient(
        project="projeto-teste",
        location="us-central1",
        model="text-multilingual-embedding-002",
        dimensions=3,
        timeout_seconds=5,
        token_provider=unknown_provider,
        transport=transport,
    )
    with pytest.raises(EmbeddingPermanentError, match="credenciais ADC"):
        asyncio.run(unknown_client.embed(("texto",), title="Documento"))


def test_google_auth_provider_reuses_credentials_and_requires_authorization_header() -> None:
    class Credentials:
        def __init__(self, *, include_header: bool) -> None:
            self.include_header = include_header
            self.calls = 0

        def before_request(
            self,
            request: object,
            method: str,
            url: str,
            headers: dict[str, str],
        ) -> None:
            del request
            assert method == "POST"
            assert url.endswith(":predict")
            self.calls += 1
            if self.include_header:
                headers["authorization"] = "Bearer adc"

    valid = Credentials(include_header=True)
    provider = GoogleAuthTokenProvider(credentials=valid)  # type: ignore[arg-type]

    assert (
        asyncio.run(provider.authorization_header("https://example.test:predict")) == "Bearer adc"
    )
    assert (
        asyncio.run(provider.authorization_header("https://example.test:predict")) == "Bearer adc"
    )
    assert valid.calls == 2

    invalid = GoogleAuthTokenProvider(
        credentials=Credentials(include_header=False)  # pyright: ignore[reportArgumentType]
    )
    with pytest.raises(EmbeddingPermanentError, match="token"):
        asyncio.run(invalid.authorization_header("https://example.test:predict"))
