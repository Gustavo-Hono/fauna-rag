"""Cliente REST mínimo para embeddings de texto no Vertex AI."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import google.auth
import httpx
from google.auth.credentials import Credentials
from google.auth.transport.requests import Request

_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
EmbeddingTaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class EmbeddingClientError(RuntimeError):
    """Falha do provedor de embeddings."""


class EmbeddingTransientError(EmbeddingClientError):
    """Falha que pode ser repetida com backoff."""


class EmbeddingPermanentError(EmbeddingClientError):
    """Falha que não deve ser repetida automaticamente."""


@dataclass(frozen=True, slots=True)
class EmbeddingVector:
    values: tuple[float, ...]
    token_count: int
    truncated: bool


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    vectors: tuple[EmbeddingVector, ...]
    input_character_count: int


class AccessTokenProvider(Protocol):
    async def authorization_header(self, url: str) -> str: ...


class GoogleAuthTokenProvider:
    """Obtém e renova ADC sem bloquear o event loop."""

    def __init__(self, credentials: Credentials | None = None) -> None:
        self._credentials = credentials
        self._lock = asyncio.Lock()

    async def authorization_header(self, url: str) -> str:
        async with self._lock:
            return await asyncio.to_thread(self._authorization_header, url)

    def _authorization_header(self, url: str) -> str:
        if self._credentials is None:
            resolved, _project = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])
            if resolved is None:
                raise EmbeddingPermanentError("ADC não forneceu credenciais")
            self._credentials = resolved
        headers: dict[str, str] = {}
        self._credentials.before_request(Request(), "POST", url, headers)
        authorization = headers.get("authorization")
        if not authorization:
            raise EmbeddingPermanentError("ADC não forneceu token de autorização")
        return authorization


class VertexEmbeddingClient:
    """Envia batches pequenos ao endpoint predict do Vertex AI."""

    def __init__(
        self,
        *,
        project: str,
        location: str,
        model: str,
        dimensions: int,
        timeout_seconds: float,
        token_provider: AccessTokenProvider | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.max_batch_size = 1 if model.startswith("gemini-embedding-") else 5
        self._timeout_seconds = timeout_seconds
        self._token_provider = token_provider or GoogleAuthTokenProvider()
        self._transport = transport
        self._url = (
            f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}/"
            f"locations/{location}/publishers/google/models/{model}:predict"
        )

    async def embed(
        self,
        texts: tuple[str, ...],
        *,
        title: str | None = None,
        task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
    ) -> EmbeddingBatch:
        if not texts or len(texts) > self.max_batch_size:
            raise EmbeddingPermanentError("tamanho do batch é inválido para o modelo")
        if any(not text for text in texts):
            raise EmbeddingPermanentError("batch contém texto vazio")
        if title is not None and not title:
            raise EmbeddingPermanentError("título do embedding é inválido")
        if task_type == "RETRIEVAL_QUERY" and title is not None:
            raise EmbeddingPermanentError("embedding de consulta não aceita título")
        try:
            authorization = await self._token_provider.authorization_header(self._url)
        except EmbeddingClientError:
            raise
        except Exception as error:
            raise EmbeddingPermanentError("não foi possível obter credenciais ADC") from error

        instances: list[dict[str, str]] = []
        for text in texts:
            instance = {"content": text, "task_type": task_type}
            if title is not None:
                instance["title"] = title
            instances.append(instance)
        payload = {
            "instances": instances,
            "parameters": {
                "autoTruncate": False,
                "outputDimensionality": self.dimensions,
            },
        }
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=self._timeout_seconds,
            ) as client:
                response = await client.post(
                    self._url,
                    headers={
                        "authorization": authorization,
                        "content-type": "application/json; charset=utf-8",
                    },
                    json=payload,
                )
        except (httpx.TimeoutException, httpx.TransportError) as error:
            raise EmbeddingTransientError("falha transitória de transporte no Vertex AI") from error

        if response.status_code in _TRANSIENT_STATUS_CODES:
            raise EmbeddingTransientError(
                f"Vertex AI respondeu com status transitório {response.status_code}"
            )
        if not response.is_success:
            raise EmbeddingPermanentError(
                f"Vertex AI respondeu com status não repetível {response.status_code}"
            )
        try:
            body = response.json()
        except ValueError as error:
            raise EmbeddingPermanentError("Vertex AI retornou JSON inválido") from error
        vectors = _parse_vectors(body, expected_count=len(texts), dimensions=self.dimensions)
        return EmbeddingBatch(
            vectors=vectors,
            input_character_count=sum(len(text) for text in texts),
        )


def _parse_vectors(
    body: Any,
    *,
    expected_count: int,
    dimensions: int,
) -> tuple[EmbeddingVector, ...]:
    if not isinstance(body, dict):
        raise EmbeddingPermanentError("resposta do Vertex AI deve ser um objeto")
    predictions = body.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != expected_count:
        raise EmbeddingPermanentError("quantidade de embeddings diverge do batch")
    vectors: list[EmbeddingVector] = []
    for prediction in predictions:
        if not isinstance(prediction, dict) or not isinstance(prediction.get("embeddings"), dict):
            raise EmbeddingPermanentError("predição do Vertex AI é inválida")
        embeddings = prediction["embeddings"]
        raw_values = embeddings.get("values")
        statistics = embeddings.get("statistics")
        if not isinstance(raw_values, list) or len(raw_values) != dimensions:
            raise EmbeddingPermanentError("dimensão retornada pelo Vertex AI é inválida")
        if not isinstance(statistics, dict):
            raise EmbeddingPermanentError("estatísticas do Vertex AI são inválidas")
        values = tuple(_finite_float(value) for value in raw_values)
        token_count = _integer(statistics.get("token_count", statistics.get("tokenCount")))
        truncated = statistics.get("truncated")
        if not isinstance(truncated, bool):
            raise EmbeddingPermanentError("indicador de truncamento é inválido")
        vectors.append(EmbeddingVector(values, token_count, truncated))
    return tuple(vectors)


def _finite_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EmbeddingPermanentError("vetor contém valor não numérico")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise EmbeddingPermanentError("vetor contém valor não finito")
    return normalized


def _integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EmbeddingPermanentError("token_count é inválido")
    normalized = int(value)
    if normalized < 0 or normalized != value:
        raise EmbeddingPermanentError("token_count é inválido")
    return normalized


__all__ = [
    "AccessTokenProvider",
    "EmbeddingBatch",
    "EmbeddingClientError",
    "EmbeddingPermanentError",
    "EmbeddingTaskType",
    "EmbeddingTransientError",
    "EmbeddingVector",
    "GoogleAuthTokenProvider",
    "VertexEmbeddingClient",
]
