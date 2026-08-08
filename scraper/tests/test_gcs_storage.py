from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from google.api_core.exceptions import NotFound, PreconditionFailed

from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.storage.gcs import (
    GcsArtifactStorage,
    GcsConfigurationError,
    GcsIntegrityError,
)

DOCUMENT_ID = "fonte-0123456789abcdef"
SHA256 = "a" * 64
CRC32C = "AAAAAA=="
PDF_KEY = f"raw/pdfs/{DOCUMENT_ID}/{SHA256}.pdf"
VERSION_KEY = f"manifests/downloads/{DOCUMENT_ID}/{SHA256}.json"
LATEST_KEY = f"manifests/downloads/{DOCUMENT_ID}/latest.json"


class FakeBlob:
    def __init__(self, name: str) -> None:
        self.name = name
        self.exists = False
        self.chunk_size: int | None = None
        self.metadata: dict[str, str] | None = None
        self.content_type: str | None = None
        self.size: int | None = None
        self.crc32c: str | None = None
        self.generation: int | None = None
        self.etag: str | None = None
        self.payload: bytes | None = None
        self.filename_upload_error: Exception | None = None
        self.string_upload_error: Exception | None = None
        self.filename_upload_calls: list[dict[str, Any]] = []
        self.string_upload_calls: list[dict[str, Any]] = []
        self.reload_calls: list[dict[str, Any]] = []

    def upload_from_filename(self, filename: str, **kwargs: Any) -> None:
        self.filename_upload_calls.append({"filename": filename, **kwargs})
        if self.filename_upload_error is not None:
            raise self.filename_upload_error
        expected_generation = kwargs.get("if_generation_match")
        live_generation = self.generation if self.exists else 0
        if expected_generation is not None and int(expected_generation) != live_generation:
            raise PreconditionFailed("generation mismatch")
        path = Path(filename)
        self.exists = True
        self.payload = path.read_bytes()
        self.content_type = str(kwargs["content_type"])
        self.size = path.stat().st_size
        checksum = kwargs.get("crc32c_checksum_value")
        self.crc32c = str(checksum) if checksum is not None else None
        self.generation = (self.generation or 0) + 1
        self.etag = "pdf-etag"

    def upload_from_string(self, payload: bytes, **kwargs: Any) -> None:
        self.string_upload_calls.append({"payload": payload, **kwargs})
        if self.string_upload_error is not None:
            raise self.string_upload_error
        expected_generation = kwargs.get("if_generation_match")
        live_generation = self.generation if self.exists else 0
        if expected_generation is not None and int(expected_generation) != live_generation:
            raise PreconditionFailed("generation mismatch")
        previous_generation = self.generation or 0
        self.exists = True
        self.payload = payload
        self.content_type = str(kwargs["content_type"])
        self.size = len(payload)
        self.generation = previous_generation + 1
        self.etag = f"manifest-etag-{self.generation}"

    def download_as_bytes(self, **_kwargs: Any) -> bytes:
        if not self.exists or self.payload is None:
            raise NotFound("missing fake blob")
        return self.payload

    def download_to_filename(self, filename: str, **_kwargs: Any) -> None:
        if not self.exists or self.payload is None:
            raise NotFound("missing fake blob")
        Path(filename).write_bytes(self.payload)

    def reload(self, **kwargs: Any) -> None:
        self.reload_calls.append(kwargs)
        if not self.exists:
            raise NotFound("missing fake blob")


class BlockingBlob(FakeBlob):
    def __init__(
        self,
        name: str,
        started: Event,
        release: Event,
    ) -> None:
        super().__init__(name)
        self.started = started
        self.release = release

    def upload_from_filename(self, filename: str, **kwargs: Any) -> None:
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test did not release upload")
        super().upload_from_filename(filename, **kwargs)


class FakeBucket:
    def __init__(self) -> None:
        self.blobs: dict[str, FakeBlob] = {}
        self.get_blob_calls: list[tuple[str, dict[str, Any]]] = []

    def blob(self, name: str) -> FakeBlob:
        return self.blobs.setdefault(name, FakeBlob(name))

    def get_blob(self, name: str, **kwargs: Any) -> FakeBlob | None:
        self.get_blob_calls.append((name, kwargs))
        blob = self.blobs.get(name)
        return blob if blob is not None and blob.exists else None


class FakeClient:
    def __init__(self, bucket: FakeBucket) -> None:
        self.fake_bucket = bucket
        self.bucket_names: list[str] = []

    def bucket(self, name: str) -> FakeBucket:
        self.bucket_names.append(name)
        return self.fake_bucket


def _storage(bucket: FakeBucket | None = None) -> tuple[GcsArtifactStorage, FakeBucket]:
    fake_bucket = bucket or FakeBucket()
    return (
        GcsArtifactStorage(
            bucket_name="test-bucket",
            raw_prefix="raw",
            manifest_prefix="manifests/downloads",
            project="test-project",
            timeout_seconds=30,
            client=FakeClient(fake_bucket),
        ),
        fake_bucket,
    )


def _manifest() -> DownloadManifest:
    instant = datetime(2026, 7, 11, 12, tzinfo=UTC)
    return DownloadManifest(
        schema_version=2,
        source_id="fonte",
        document_id=DOCUMENT_ID,
        title="Documento",
        publisher="ICMBio",
        source_page_url="https://www.gov.br/icmbio/pagina",
        pdf_url="https://www.gov.br/icmbio/documento.pdf",
        resolved_pdf_url="https://www.gov.br/icmbio/documento.pdf",
        category="teste",
        volume=None,
        storage_provider="gcs",
        storage_uri=f"gs://test-bucket/{PDF_KEY}",
        storage_version_token="1",
        storage_etag="pdf-etag",
        storage_crc32c=CRC32C,
        sha256=SHA256,
        content_length=9,
        etag='"source-etag"',
        last_modified="Sat, 11 Jul 2026 12:00:00 GMT",
        downloaded_at=instant,
        discovered_at=instant,
    )


def _existing_pdf(blob: FakeBlob, *, crc32c: str = CRC32C) -> None:
    blob.exists = True
    blob.metadata = {"document_id": DOCUMENT_ID, "sha256": SHA256}
    blob.content_type = "application/pdf"
    blob.size = 9
    blob.crc32c = crc32c
    blob.generation = 7
    blob.etag = "existing-etag"
    blob.payload = b"%PDF-test"


def test_pdf_uri_uses_deterministic_layout_and_normalized_prefixes() -> None:
    bucket = FakeBucket()
    storage = GcsArtifactStorage(
        bucket_name="test-bucket",
        raw_prefix="/artifacts/raw/",
        manifest_prefix="/state/downloads/",
        project=None,
        timeout_seconds=30,
        client=FakeClient(bucket),
    )

    assert storage.pdf_uri(DOCUMENT_ID, SHA256) == (
        f"gs://test-bucket/artifacts/raw/pdfs/{DOCUMENT_ID}/{SHA256}.pdf"
    )


@pytest.mark.parametrize(
    ("document_id", "sha256"),
    [("../escape", SHA256), (DOCUMENT_ID, "A" * 64), (DOCUMENT_ID, "abc")],
)
def test_pdf_uri_rejects_unsafe_identifiers(document_id: str, sha256: str) -> None:
    storage, _ = _storage()

    with pytest.raises(GcsConfigurationError):
        storage.pdf_uri(document_id, sha256)


def test_upload_pdf_creates_immutable_object_and_returns_server_metadata(
    tmp_path: Path,
) -> None:
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-test")
    storage, bucket = _storage()

    stored = asyncio.run(
        storage.upload_pdf(
            document_id=DOCUMENT_ID,
            sha256=SHA256,
            crc32c=CRC32C,
            content_length=9,
            path=path,
            metadata={"source_id": "fonte"},
        )
    )

    blob = bucket.blobs[PDF_KEY]
    assert stored.uri == f"gs://test-bucket/{PDF_KEY}"
    assert stored.size == 9
    assert stored.crc32c == CRC32C
    assert stored.provider == "gcs"
    assert stored.version_token == "1"
    assert blob.metadata == {
        "source_id": "fonte",
        "document_id": DOCUMENT_ID,
        "sha256": SHA256,
    }
    assert blob.chunk_size == 8 * 1024 * 1024
    assert blob.filename_upload_calls[0]["if_generation_match"] == 0
    assert blob.filename_upload_calls[0]["checksum"] == "crc32c"
    assert blob.filename_upload_calls[0]["crc32c_checksum_value"] == CRC32C


def test_upload_pdf_waits_for_worker_before_propagating_cancellation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-test")
    started = Event()
    release = Event()
    bucket = FakeBucket()
    bucket.blobs[PDF_KEY] = BlockingBlob(PDF_KEY, started, release)
    storage, _ = _storage(bucket)

    async def scenario() -> None:
        task = asyncio.create_task(
            storage.upload_pdf(
                document_id=DOCUMENT_ID,
                sha256=SHA256,
                crc32c=CRC32C,
                content_length=9,
                path=path,
                metadata={},
            )
        )
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


def test_upload_pdf_accepts_equivalent_precondition_collision(tmp_path: Path) -> None:
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-test")
    storage, bucket = _storage()
    blob = bucket.blob(PDF_KEY)
    _existing_pdf(blob)
    blob.filename_upload_error = PreconditionFailed("already exists")

    stored = asyncio.run(
        storage.upload_pdf(
            document_id=DOCUMENT_ID,
            sha256=SHA256,
            crc32c=CRC32C,
            content_length=9,
            path=path,
            metadata={},
        )
    )

    assert stored.provider == "gcs"
    assert stored.version_token == "7"
    assert len(blob.reload_calls) == 1


def test_upload_pdf_rejects_divergent_precondition_collision(tmp_path: Path) -> None:
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-test")
    storage, bucket = _storage()
    blob = bucket.blob(PDF_KEY)
    _existing_pdf(blob, crc32c="BBBBBB==")
    blob.filename_upload_error = PreconditionFailed("already exists")

    with pytest.raises(GcsIntegrityError, match="CRC32C"):
        asyncio.run(
            storage.upload_pdf(
                document_id=DOCUMENT_ID,
                sha256=SHA256,
                crc32c=CRC32C,
                content_length=9,
                path=path,
                metadata={},
            )
        )


def test_get_pdf_validates_remote_integrity() -> None:
    storage, bucket = _storage()
    blob = bucket.blob(PDF_KEY)
    _existing_pdf(blob)

    stored = asyncio.run(storage.get_pdf(DOCUMENT_ID, SHA256))

    assert stored is not None
    assert stored.provider == "gcs"
    assert stored.version_token == "7"
    blob.metadata = {"document_id": "outro", "sha256": SHA256}
    with pytest.raises(GcsIntegrityError, match="metadata"):
        asyncio.run(storage.get_pdf(DOCUMENT_ID, SHA256))


def test_upload_manifest_creates_version_and_latest_with_preconditions() -> None:
    manifest = _manifest()
    storage, bucket = _storage()

    asyncio.run(storage.upload_download_manifest(manifest))

    version_blob = bucket.blobs[VERSION_KEY]
    latest_blob = bucket.blobs[LATEST_KEY]
    assert version_blob.payload is not None
    assert DownloadManifest.model_validate_json(version_blob.payload) == manifest
    assert latest_blob.payload == version_blob.payload
    assert version_blob.string_upload_calls[0]["if_generation_match"] == 0
    assert latest_blob.string_upload_calls[0]["if_generation_match"] == 0


def test_upload_manifest_accepts_equivalent_version_collision() -> None:
    manifest = _manifest()
    storage, bucket = _storage()
    version_blob = bucket.blob(VERSION_KEY)
    version_blob.exists = True
    version_blob.payload = manifest.model_dump_json().encode("utf-8")
    version_blob.generation = 4
    version_blob.string_upload_error = PreconditionFailed("already exists")

    asyncio.run(storage.upload_download_manifest(manifest))

    assert bucket.blobs[LATEST_KEY].payload == version_blob.payload


def test_version_manifest_keeps_first_observation_but_refreshes_latest() -> None:
    first = _manifest()
    refreshed = first.model_copy(
        update={
            "title": "Título atualizado",
            "etag": '"source-etag-v2"',
        }
    )
    storage, bucket = _storage()
    version_blob = bucket.blob(VERSION_KEY)
    version_blob.exists = True
    version_blob.payload = first.model_dump_json().encode("utf-8")
    version_blob.generation = 4
    version_blob.string_upload_error = PreconditionFailed("already exists")

    asyncio.run(storage.upload_download_manifest(refreshed))

    assert version_blob.payload == first.model_dump_json().encode("utf-8")
    assert bucket.blobs[LATEST_KEY].payload == refreshed.model_dump_json().encode("utf-8")


@pytest.mark.parametrize(
    "updates",
    [
        {"storage_crc32c": "BBBBBB=="},
        {"content_length": 10},
        {"storage_version_token": "2"},
        {"source_id": "outra"},
    ],
)
def test_upload_manifest_rejects_divergent_version_collision(
    updates: dict[str, Any],
) -> None:
    manifest = _manifest()
    divergent = manifest.model_copy(update=updates)
    storage, bucket = _storage()
    version_blob = bucket.blob(VERSION_KEY)
    version_blob.exists = True
    version_blob.payload = divergent.model_dump_json().encode("utf-8")
    version_blob.generation = 4
    version_blob.string_upload_error = PreconditionFailed("already exists")

    with pytest.raises(GcsIntegrityError, match="imut"):
        asyncio.run(storage.upload_download_manifest(manifest))


@pytest.mark.parametrize("same_payload", [True, False])
def test_latest_manifest_handles_concurrent_update(same_payload: bool) -> None:
    manifest = _manifest()
    storage, bucket = _storage()
    latest_blob = bucket.blob(LATEST_KEY)
    latest_blob.exists = True
    latest_blob.generation = 8
    current = (
        manifest
        if same_payload
        else manifest.model_copy(
            update={"downloaded_at": manifest.downloaded_at + timedelta(seconds=1)}
        )
    )
    latest_blob.payload = current.model_dump_json().encode("utf-8")
    latest_blob.string_upload_error = PreconditionFailed("concurrent update")

    if same_payload:
        asyncio.run(
            storage.upload_download_manifest(
                manifest,
                expected_latest_version_token="8",
            )
        )
    else:
        with pytest.raises(GcsIntegrityError, match="concorrentemente"):
            asyncio.run(
                storage.upload_download_manifest(
                    manifest,
                    expected_latest_version_token="8",
                )
            )

    assert latest_blob.string_upload_calls[0]["if_generation_match"] == 8


def test_stale_latest_generation_cannot_overwrite_newer_manifest() -> None:
    stale = _manifest()
    current = stale.model_copy(update={"downloaded_at": stale.downloaded_at + timedelta(seconds=1)})
    storage, bucket = _storage()
    latest_blob = bucket.blob(LATEST_KEY)
    latest_blob.exists = True
    latest_blob.generation = 10
    latest_blob.payload = current.model_dump_json().encode("utf-8")

    with pytest.raises(GcsIntegrityError, match="concorrentemente"):
        asyncio.run(
            storage.upload_download_manifest(
                stale,
                expected_latest_version_token="8",
            )
        )

    assert latest_blob.string_upload_calls[0]["if_generation_match"] == 8
    assert latest_blob.payload == current.model_dump_json().encode("utf-8")


def test_get_download_manifest_rejects_swapped_document() -> None:
    manifest = _manifest().model_copy(update={"document_id": "outro-documento"})
    storage, bucket = _storage()
    latest_blob = bucket.blob(LATEST_KEY)
    latest_blob.exists = True
    latest_blob.generation = 2
    latest_blob.payload = manifest.model_dump_json().encode("utf-8")

    with pytest.raises(GcsIntegrityError, match="outro document_id"):
        asyncio.run(storage.get_download_manifest(DOCUMENT_ID))


def test_get_download_manifest_returns_none_or_valid_latest() -> None:
    manifest = _manifest()
    storage, bucket = _storage()

    assert asyncio.run(storage.get_download_manifest(DOCUMENT_ID)) is None
    latest_blob = bucket.blob(LATEST_KEY)
    latest_blob.exists = True
    latest_blob.generation = 9
    latest_blob.payload = manifest.model_dump_json().encode("utf-8")

    state = asyncio.run(storage.get_download_manifest(DOCUMENT_ID))

    assert state is not None
    assert state.manifest == manifest
    assert state.version_token == "9"


def test_download_pdf_materializes_exact_generation(tmp_path: Path) -> None:
    manifest = _manifest()
    storage, bucket = _storage()
    blob = bucket.blob(PDF_KEY)
    _existing_pdf(blob)
    blob.generation = int(manifest.storage_version_token)
    destination = tmp_path / "downloaded.pdf"

    stored = asyncio.run(storage.download_pdf(manifest, destination))

    assert destination.read_bytes() == b"%PDF-test"
    assert stored.version_token == manifest.storage_version_token
    assert bucket.get_blob_calls[-1][1]["generation"] == int(manifest.storage_version_token)


def test_generic_artifact_is_immutable_and_latest_can_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "pages.jsonl"
    path.write_bytes(b'{"page":1}\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    storage, bucket = _storage()
    key = "processed/pages/document/hash/v1/pages.jsonl"

    first = asyncio.run(
        storage.upload_artifact(
            key=key,
            path=path,
            content_type="application/x-ndjson",
            sha256=digest,
        )
    )
    converged = asyncio.run(
        storage.upload_artifact(
            key=key,
            path=path,
            content_type="application/x-ndjson",
            sha256=digest,
        )
    )
    latest_key = "manifests/extractions/document/latest.json"
    latest = asyncio.run(
        storage.upload_artifact(
            key=latest_key,
            path=path,
            content_type="application/json",
            sha256=digest,
            overwrite=True,
        )
    )

    assert first.sha256 == digest
    assert converged.sha256 == digest
    assert latest.key == latest_key
    assert bucket.blobs[key].filename_upload_calls[0]["if_generation_match"] == 0
    assert "if_generation_match" not in bucket.blobs[latest_key].filename_upload_calls[0]
    assert asyncio.run(storage.read_artifact(key, max_size_bytes=100)) == path.read_bytes()
    downloaded = tmp_path / "downloaded.jsonl"
    downloaded_state = asyncio.run(storage.download_artifact(key, downloaded))
    assert downloaded.read_bytes() == path.read_bytes()
    assert downloaded_state.sha256 == digest


def test_generic_artifact_rejects_divergent_collision(tmp_path: Path) -> None:
    path = tmp_path / "pages.jsonl"
    path.write_bytes(b"requested\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    storage, bucket = _storage()
    key = "processed/pages/document/hash/v1/pages.jsonl"
    blob = bucket.blob(key)
    blob.exists = True
    blob.payload = b"existing\n"
    blob.size = len(blob.payload)
    blob.content_type = "application/x-ndjson"
    blob.metadata = {"sha256": hashlib.sha256(blob.payload).hexdigest()}
    blob.generation = 3
    blob.etag = "existing-etag"
    blob.filename_upload_error = PreconditionFailed("already exists")

    with pytest.raises(GcsIntegrityError, match="diverge"):
        asyncio.run(
            storage.upload_artifact(
                key=key,
                path=path,
                content_type="application/x-ndjson",
                sha256=digest,
            )
        )
