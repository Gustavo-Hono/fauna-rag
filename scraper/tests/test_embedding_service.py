from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import fauna_rag_scraper.embeddings.service as embedding_service_module
from fauna_rag_scraper.chunking.models import ChunkingManifest
from fauna_rag_scraper.config import ScraperSettings
from fauna_rag_scraper.embeddings.client import (
    EmbeddingBatch,
    EmbeddingPermanentError,
    EmbeddingTransientError,
    EmbeddingVector,
)
from fauna_rag_scraper.embeddings.service import EmbeddingIntegrityError, EmbeddingService
from fauna_rag_scraper.extraction.models import ExtractedPage
from fauna_rag_scraper.logging import configure_logging
from pdf_fixtures import (
    DOCUMENT_ID,
    MemoryArtifactStorage,
    chunking_manifest,
    download_manifest,
    extraction_manifest,
    text_chunk,
    text_chunks_payload,
)

MODEL = "text-multilingual-embedding-002"


def _settings(tmp_path: Path, *, model: str = MODEL) -> ScraperSettings:
    return ScraperSettings.model_construct(
        log_level="CRITICAL",
        storage_processed_prefix="processed",
        storage_embedding_manifest_prefix="manifests/embeddings",
        embedding_cache_directory=tmp_path / "embedding-cache",
        embedding_model=model,
        embedding_dimensions=3,
        embedding_batch_size=2,
        embedding_max_attempts=3,
        embedding_retry_base_seconds=0,
    )


def _seed(
    tmp_path: Path,
    count: int = 5,
) -> tuple[ChunkingManifest, MemoryArtifactStorage]:
    del tmp_path
    download = download_manifest(b"%PDF-test")
    page = ExtractedPage(
        document_id=DOCUMENT_ID,
        document_sha256=download.sha256,
        pdf_page_index=0,
        page_number=1,
        text="texto",
        character_count=5,
        extraction_status="ok",
    )
    extraction = extraction_manifest(download, [page])
    chunks = [text_chunk(download.sha256, index, f"texto chunk {index}") for index in range(count)]
    manifest = chunking_manifest(extraction, chunks)
    storage = MemoryArtifactStorage(download, b"%PDF-test")
    storage.seed_artifact(_chunks_key(download.sha256), text_chunks_payload(chunks))
    return manifest, storage


def _chunks_key(sha256: str) -> str:
    return f"processed/chunks/{DOCUMENT_ID}/{sha256}/v1/v1/chunks.jsonl"


def _keys(
    sha256: str,
    *,
    model: str = MODEL,
    version: str = "v1",
) -> tuple[str, str, str]:
    embeddings = (
        f"processed/embeddings/{DOCUMENT_ID}/{sha256}/v1/v1/{version}/{model}/embeddings.jsonl"
    )
    manifest = f"manifests/embeddings/{DOCUMENT_ID}/{sha256}/v1/v1/{version}/{model}.json"
    latest = f"manifests/embeddings/{DOCUMENT_ID}/latest.json"
    return embeddings, manifest, latest


class RecordingEmbeddingClient:
    dimensions = 3
    max_batch_size = 5

    def __init__(
        self,
        *,
        model: str = MODEL,
        cancel_text: str | None = None,
        transient_failures: int = 0,
        permanent_failure: bool = False,
        truncated: bool = False,
        offset: float = 0,
    ) -> None:
        self.model = model
        self.cancel_text = cancel_text
        self.transient_failures = transient_failures
        self.permanent_failure = permanent_failure
        self.truncated = truncated
        self.offset = offset
        self.calls: list[tuple[str, ...]] = []

    async def embed(self, texts: tuple[str, ...], *, title: str) -> EmbeddingBatch:
        assert title == "Documento de teste"
        self.calls.append(texts)
        if self.cancel_text in texts:
            raise asyncio.CancelledError
        if self.transient_failures:
            self.transient_failures -= 1
            raise EmbeddingTransientError("temporário")
        if self.permanent_failure:
            raise EmbeddingPermanentError("permanente")
        vectors = tuple(
            EmbeddingVector(
                (self.offset + index + 0.1, index + 0.2, index + 0.3),
                len(text.split()),
                self.truncated,
            )
            for index, text in enumerate(texts)
        )
        return EmbeddingBatch(vectors, sum(len(text) for text in texts))


class InvalidBatchClient(RecordingEmbeddingClient):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    async def embed(self, texts: tuple[str, ...], *, title: str) -> EmbeddingBatch:
        result = await super().embed(texts, title=title)
        if self.mode == "count":
            return EmbeddingBatch(result.vectors[:-1], result.input_character_count)
        if self.mode == "characters":
            return EmbeddingBatch(result.vectors, result.input_character_count + 1)
        if self.mode == "dimension":
            vectors = tuple(EmbeddingVector((0.1, 0.2), 1, False) for _text in texts)
            return EmbeddingBatch(vectors, result.input_character_count)
        raise AssertionError("modo inválido")


def test_batches_publishes_in_order_and_is_unchanged(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path)
    client = RecordingEmbeddingClient()
    service = EmbeddingService(
        settings=_settings(tmp_path),
        storage=storage,
        logger=configure_logging("CRITICAL"),
        client=client,
    )

    first = asyncio.run(service.run([chunking]))
    uploads_after_first = len(storage.uploads)
    calls_after_first = len(client.calls)
    second = asyncio.run(service.run([chunking]))
    embeddings_key, version_key, latest_key = _keys(chunking.document_sha256)

    assert first.embedded_count == 1
    assert first.embedded_chunks == 5
    assert first.request_count == 3
    assert [len(batch) for batch in client.calls] == [2, 2, 1]
    assert [key for key, _overwrite in storage.uploads[:3]] == [
        embeddings_key,
        version_key,
        latest_key,
    ]
    assert [overwrite for _key, overwrite in storage.uploads[:3]] == [False, False, True]
    assert second.unchanged_count == 1
    assert len(storage.uploads) == uploads_after_first
    assert len(client.calls) == calls_after_first
    embedded = [json.loads(line) for line in storage.objects[embeddings_key].splitlines()]
    assert [item["chunk_index"] for item in embedded] == list(range(5))
    assert all("text" not in item for item in embedded)
    assert all(len(item["embedding"]) == 3 for item in embedded)


def test_resume_does_not_embed_confirmed_chunks(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path, count=5)
    settings = _settings(tmp_path)
    cancelling = RecordingEmbeddingClient(cancel_text="texto chunk 2")
    service = EmbeddingService(
        settings=settings,
        storage=storage,
        logger=configure_logging("CRITICAL"),
        client=cancelling,
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(service.run([chunking]))

    resumed_client = RecordingEmbeddingClient()
    result = asyncio.run(
        EmbeddingService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=resumed_client,
        ).run([chunking])
    )

    assert result.resumed_count == 1
    assert result.resumed_chunks == 2
    assert cancelling.calls == [
        ("texto chunk 0", "texto chunk 1"),
        ("texto chunk 2", "texto chunk 3"),
    ]
    assert resumed_client.calls == [
        ("texto chunk 2", "texto chunk 3"),
        ("texto chunk 4",),
    ]


def test_resume_discards_vectors_written_before_unconfirmed_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunking, storage = _seed(tmp_path, count=3)
    settings = _settings(tmp_path)
    original_write = embedding_service_module.write_checkpoint
    calls = 0

    def interrupt_after_append(path: Path, checkpoint: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise asyncio.CancelledError
        original_write(path, checkpoint)  # type: ignore[arg-type]

    monkeypatch.setattr(embedding_service_module, "write_checkpoint", interrupt_after_append)
    first_client = RecordingEmbeddingClient()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            EmbeddingService(
                settings=settings,
                storage=storage,
                logger=configure_logging("CRITICAL"),
                client=first_client,
            ).run([chunking])
        )

    monkeypatch.setattr(embedding_service_module, "write_checkpoint", original_write)
    resumed_client = RecordingEmbeddingClient()
    result = asyncio.run(
        EmbeddingService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=resumed_client,
        ).run([chunking])
    )

    assert first_client.calls == [("texto chunk 0", "texto chunk 1")]
    assert resumed_client.calls == [
        ("texto chunk 0", "texto chunk 1"),
        ("texto chunk 2",),
    ]
    assert result.resumed_chunks == 0
    assert result.embedded_chunks == 3


def test_retries_only_transient_failures(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path, count=1)
    transient = RecordingEmbeddingClient(transient_failures=2)
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    result = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=transient,
            sleep=sleep,
        ).run([chunking])
    )

    assert result.failed_count == 0
    assert len(transient.calls) == 3
    assert delays == [0, 0]

    other_chunking, other_storage = _seed(tmp_path / "other", count=1)
    permanent = RecordingEmbeddingClient(permanent_failure=True)
    failed = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path / "other"),
            storage=other_storage,
            logger=configure_logging("CRITICAL"),
            client=permanent,
        ).run([other_chunking])
    )
    assert failed.failed_count == 1
    assert len(permanent.calls) == 1


def test_exhausts_transient_retries_with_exponential_backoff(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path, count=1)
    settings = _settings(tmp_path).model_copy(
        update={"embedding_retry_base_seconds": 0.25, "embedding_max_attempts": 4}
    )
    client = RecordingEmbeddingClient(transient_failures=10)
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    result = asyncio.run(
        EmbeddingService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=client,
            sleep=sleep,
        ).run([chunking])
    )

    assert result.failed_count == 1
    assert len(client.calls) == 4
    assert delays == [0.25, 0.5, 1.0]
    assert storage.uploads == []


def test_rejects_truncated_vector_without_publishing(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path, count=1)

    result = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(truncated=True),
        ).run([chunking])
    )

    assert result.failed_count == 1
    assert storage.uploads == []


@pytest.mark.parametrize("mode", ["count", "characters", "dimension"])
def test_rejects_inconsistent_batch_result_without_advancing_checkpoint(
    tmp_path: Path,
    mode: str,
) -> None:
    chunking, storage = _seed(tmp_path, count=2)
    settings = _settings(tmp_path)

    result = asyncio.run(
        EmbeddingService(
            settings=settings,
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=InvalidBatchClient(mode),
        ).run([chunking])
    )

    assert result.failed_count == 1
    assert storage.uploads == []
    embeddings_path = next(settings.embedding_cache_directory.rglob("embeddings.jsonl"), None)
    if mode == "dimension":
        assert embeddings_path is None or embeddings_path.read_text() == ""
    else:
        assert embeddings_path is None


def test_force_reuses_remote_manifest_despite_new_timestamps(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path, count=2)
    first_time = datetime(2026, 8, 12, 12, tzinfo=UTC)
    first = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
            now=lambda: first_time,
        ).run([chunking])
    )
    canonical = first.manifests[0]
    version_key = _keys(chunking.document_sha256)[1]
    version_uploads = sum(key == version_key for key, _overwrite in storage.uploads)

    second = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
            now=lambda: first_time + timedelta(days=1),
        ).run([chunking], force=True)
    )

    assert second.failed_count == 0
    assert second.manifests[0] == canonical
    assert sum(key == version_key for key, _overwrite in storage.uploads) == version_uploads
    assert storage.artifact_download_count == 1


@pytest.mark.parametrize("invalid_payload", [b"{", b"[]"])
def test_force_rejects_invalid_remote_manifest(
    tmp_path: Path,
    invalid_payload: bytes,
) -> None:
    chunking, storage = _seed(tmp_path, count=1)
    version_key = _keys(chunking.document_sha256)[1]
    storage.seed_artifact(version_key, invalid_payload, content_type="application/json")

    result = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
        ).run([chunking], force=True)
    )

    assert result.failed_count == 1


def test_force_rejects_manifest_or_vector_divergence(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path, count=1)
    first = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
        ).run([chunking])
    )
    version_key = _keys(chunking.document_sha256)[1]
    divergent = first.manifests[0].model_copy(update={"input_token_count": 999})
    storage.objects[version_key] = divergent.model_dump_json().encode()

    manifest_result = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
        ).run([chunking], force=True)
    )
    assert manifest_result.failed_count == 1

    other_chunking, other_storage = _seed(tmp_path / "vector", count=1)
    asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path / "vector"),
            storage=other_storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
        ).run([other_chunking])
    )
    vector_result = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path / "vector"),
            storage=other_storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(offset=10),
        ).run([other_chunking], force=True)
    )
    assert vector_result.failed_count == 1


def test_new_model_and_version_use_new_artifacts_and_same_chunks_cache(
    tmp_path: Path,
) -> None:
    chunking, storage = _seed(tmp_path, count=1)
    first = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
            embedding_version="v1",
        ).run([chunking])
    )
    second_model = "gemini-embedding-001"
    second = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path, model=second_model),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(model=second_model),
            embedding_version="v2",
        ).run([chunking])
    )

    assert first.embedded_count == second.embedded_count == 1
    assert storage.artifact_download_count == 1
    assert _keys(chunking.document_sha256, model=MODEL, version="v1")[0] in storage.objects
    assert _keys(chunking.document_sha256, model=second_model, version="v2")[0] in storage.objects


def test_client_configuration_must_match_settings(tmp_path: Path) -> None:
    _chunking, storage = _seed(tmp_path, count=1)

    with pytest.raises(EmbeddingIntegrityError, match="modelo"):
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(model="outro-modelo"),
        )

    wrong_dimensions = RecordingEmbeddingClient()
    wrong_dimensions.dimensions = 2
    with pytest.raises(EmbeddingIntegrityError, match="dimensão"):
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=wrong_dimensions,
        )

    no_batches = RecordingEmbeddingClient()
    no_batches.max_batch_size = 0
    with pytest.raises(EmbeddingIntegrityError, match="batches"):
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=no_batches,
        )


def test_provider_batch_limit_overrides_larger_configured_batch(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path, count=3)
    client = RecordingEmbeddingClient()
    client.max_batch_size = 1

    result = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=client,
        ).run([chunking])
    )

    assert result.failed_count == 0
    assert [len(batch) for batch in client.calls] == [1, 1, 1]
    assert result.request_count == 3


def test_unchanged_run_repairs_missing_latest_without_calling_provider(tmp_path: Path) -> None:
    chunking, storage = _seed(tmp_path, count=1)
    first_client = RecordingEmbeddingClient()
    first = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=first_client,
        ).run([chunking])
    )
    latest_key = _keys(chunking.document_sha256)[2]
    del storage.objects[latest_key]
    del storage.content_types[latest_key]
    del storage.sha256s[latest_key]
    second_client = RecordingEmbeddingClient(permanent_failure=True)

    second = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=second_client,
        ).run([chunking])
    )

    assert first.embedded_count == 1
    assert second.unchanged_count == 1
    assert second_client.calls == []
    assert storage.uploads[-1] == (latest_key, True)


def test_unchanged_run_rejects_corrupt_remote_vectors_without_provider_call(
    tmp_path: Path,
) -> None:
    chunking, storage = _seed(tmp_path, count=1)
    first = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
        ).run([chunking])
    )
    assert first.embedded_count == 1
    embeddings_key = _keys(chunking.document_sha256)[0]
    storage.sha256s[embeddings_key] = "f" * 64
    client = RecordingEmbeddingClient()

    second = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=client,
        ).run([chunking])
    )

    assert second.failed_count == 1
    assert client.calls == []


@pytest.mark.parametrize("mode", ["gap", "missing", "extra", "foreign"])
def test_rejects_structurally_invalid_chunks_input(tmp_path: Path, mode: str) -> None:
    chunking, storage = _seed(tmp_path, count=2)
    chunks = [
        text_chunk(chunking.document_sha256, 0, "texto chunk 0"),
        text_chunk(chunking.document_sha256, 1, "texto chunk 1"),
    ]
    if mode == "gap":
        chunks[0] = chunks[0].model_copy(update={"chunk_index": 1})
        chunks = chunks[:1]
    elif mode == "missing":
        chunks = chunks[:1]
    elif mode == "foreign":
        chunks[0] = chunks[0].model_copy(update={"document_sha256": "f" * 64})
    else:
        chunking = chunking.model_copy(update={"chunk_count": 1})
    payload = text_chunks_payload(chunks)
    chunking = chunking.model_copy(
        update={
            "chunks_sha256": hashlib.sha256(payload).hexdigest(),
            "chunks_content_length": len(payload),
        }
    )
    storage.seed_artifact(_chunks_key(chunking.document_sha256), payload)

    result = asyncio.run(
        EmbeddingService(
            settings=_settings(tmp_path),
            storage=storage,
            logger=configure_logging("CRITICAL"),
            client=RecordingEmbeddingClient(),
        ).run([chunking])
    )

    assert result.failed_count == 1
    assert storage.uploads == []
