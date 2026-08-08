from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.storage.s3 import (
    S3ArtifactStorage,
    S3ConfigurationError,
    S3IntegrityError,
)

DOCUMENT_ID = "fonte-0123456789abcdef"
SHA256 = "a" * 64
CRC32C = "AAAAAA=="
PDF_KEY = f"raw/pdfs/{DOCUMENT_ID}/{SHA256}.pdf"
VERSION_KEY = f"manifests/downloads/{DOCUMENT_ID}/{SHA256}.json"
LATEST_KEY = f"manifests/downloads/{DOCUMENT_ID}/latest.json"


def _client_error(code: str, status: int, operation: str) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        operation,
    )


@dataclass(slots=True)
class FakeS3Object:
    body: bytes
    content_type: str
    metadata: dict[str, str]
    etag: str
    version_id: str
    crc32c: str | None = None


class FakeStreamingBody:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._read = False

    def read(self, amount: int | None = None) -> bytes:
        if self._read:
            return b""
        if amount is not None and amount >= 0 and amount < len(self._payload):
            chunk = self._payload[:amount]
            self._payload = self._payload[amount:]
            return chunk
        self._read = True
        return self._payload

    def close(self) -> None:
        self._read = True

    def __enter__(self) -> FakeStreamingBody:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class FakeS3Client:
    """Fake pequeno, mas com as precondições relevantes do PutObject."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], FakeS3Object] = {}
        self.put_object_calls: list[dict[str, Any]] = []
        self.head_object_calls: list[dict[str, Any]] = []
        self.get_object_calls: list[dict[str, Any]] = []
        self._version = 0
        self._next_put_errors: dict[tuple[str, str], list[ClientError]] = {}

    def seed(
        self,
        *,
        bucket: str = "test-bucket",
        key: str,
        body: bytes,
        content_type: str,
        metadata: dict[str, str] | None = None,
        etag: str = '"seed-etag"',
        version_id: str = "seed-version",
        crc32c: str | None = None,
    ) -> FakeS3Object:
        obj = FakeS3Object(
            body=body,
            content_type=content_type,
            metadata={key.lower(): value for key, value in (metadata or {}).items()},
            etag=etag,
            version_id=version_id,
            crc32c=crc32c,
        )
        self.objects[(bucket, key)] = obj
        return obj

    def fail_next_put(
        self,
        *,
        key: str,
        code: str = "ConditionalRequestConflict",
        status: int = 409,
        bucket: str = "test-bucket",
    ) -> None:
        self._next_put_errors.setdefault((bucket, key), []).append(
            _client_error(code, status, "PutObject")
        )

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        self.put_object_calls.append(dict(kwargs))
        bucket = str(kwargs["Bucket"])
        key = str(kwargs["Key"])
        identity = (bucket, key)
        current = self.objects.get(identity)

        queued = self._next_put_errors.get(identity)
        if queued:
            raise queued.pop(0)
        if kwargs.get("IfNoneMatch") == "*" and current is not None:
            raise _client_error("PreconditionFailed", 412, "PutObject")
        if "IfMatch" in kwargs and (current is None or current.etag != str(kwargs["IfMatch"])):
            raise _client_error("PreconditionFailed", 412, "PutObject")

        raw_body = kwargs["Body"]
        if hasattr(raw_body, "read"):
            body = raw_body.read()
        else:
            body = bytes(raw_body)
        assert isinstance(body, bytes)
        if "ContentLength" in kwargs:
            assert int(kwargs["ContentLength"]) == len(body)

        self._version += 1
        digest = hashlib.md5(body, usedforsecurity=False).hexdigest()
        etag = f'"{digest}"'
        metadata = {
            name.lower(): str(value) for name, value in dict(kwargs.get("Metadata", {})).items()
        }
        crc32c = kwargs.get("ChecksumCRC32C") or metadata.get("crc32c")
        obj = FakeS3Object(
            body=body,
            content_type=str(kwargs.get("ContentType", "binary/octet-stream")),
            metadata=metadata,
            etag=etag,
            version_id=f"version-{self._version}",
            crc32c=str(crc32c) if crc32c is not None else None,
        )
        self.objects[identity] = obj
        response: dict[str, Any] = {"ETag": etag, "VersionId": obj.version_id}
        if obj.crc32c is not None:
            response["ChecksumCRC32C"] = obj.crc32c
        return response

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        self.head_object_calls.append(dict(kwargs))
        obj = self._lookup(kwargs, "HeadObject")
        return self._metadata_response(obj)

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        self.get_object_calls.append(dict(kwargs))
        obj = self._lookup(kwargs, "GetObject")
        response = self._metadata_response(obj)
        response["Body"] = FakeStreamingBody(obj.body)
        return response

    def _lookup(self, kwargs: dict[str, Any], operation: str) -> FakeS3Object:
        identity = (str(kwargs["Bucket"]), str(kwargs["Key"]))
        try:
            return self.objects[identity]
        except KeyError as error:
            raise _client_error("NoSuchKey", 404, operation) from error

    @staticmethod
    def _metadata_response(obj: FakeS3Object) -> dict[str, Any]:
        response: dict[str, Any] = {
            "ContentLength": len(obj.body),
            "ContentType": obj.content_type,
            "Metadata": dict(obj.metadata),
            "ETag": obj.etag,
            "VersionId": obj.version_id,
        }
        if obj.crc32c is not None:
            response["ChecksumCRC32C"] = obj.crc32c
        return response


def _storage(
    client: FakeS3Client | None = None,
) -> tuple[S3ArtifactStorage, FakeS3Client]:
    fake_client = client or FakeS3Client()
    return (
        S3ArtifactStorage(
            bucket_name="test-bucket",
            raw_prefix="raw",
            manifest_prefix="manifests/downloads",
            endpoint_url="http://127.0.0.1:9000",
            region_name="us-east-1",
            access_key_id="minioadmin",
            secret_access_key="minioadmin",
            timeout_seconds=30,
            addressing_style="path",
            client=fake_client,
        ),
        fake_client,
    )


def _manifest(**updates: Any) -> DownloadManifest:
    instant = datetime(2026, 7, 11, 12, tzinfo=UTC)
    values: dict[str, Any] = {
        "schema_version": 2,
        "source_id": "fonte",
        "document_id": DOCUMENT_ID,
        "title": "Documento",
        "publisher": "ICMBio",
        "source_page_url": "https://www.gov.br/icmbio/pagina",
        "pdf_url": "https://www.gov.br/icmbio/documento.pdf",
        "resolved_pdf_url": "https://www.gov.br/icmbio/documento.pdf",
        "category": "teste",
        "volume": None,
        "storage_provider": "s3",
        "storage_uri": f"s3://test-bucket/{PDF_KEY}",
        "storage_version_token": "pdf-version-1",
        "storage_etag": '"pdf-etag"',
        "storage_crc32c": CRC32C,
        "sha256": SHA256,
        "content_length": 9,
        "etag": '"source-etag"',
        "last_modified": "Sat, 11 Jul 2026 12:00:00 GMT",
        "downloaded_at": instant,
        "discovered_at": instant,
    }
    values.update(updates)
    return DownloadManifest(**values)


def _seed_pdf(
    client: FakeS3Client,
    *,
    crc32c: str = CRC32C,
    metadata: dict[str, str] | None = None,
) -> FakeS3Object:
    return client.seed(
        key=PDF_KEY,
        body=b"%PDF-test",
        content_type="application/pdf",
        metadata=metadata
        or {
            "document_id": DOCUMENT_ID,
            "sha256": SHA256,
            "crc32c": crc32c,
        },
        etag='"existing-etag"',
        version_id="existing-version",
        crc32c=crc32c,
    )


def test_pdf_uri_uses_s3_scheme_and_normalized_prefixes() -> None:
    client = FakeS3Client()
    storage = S3ArtifactStorage(
        bucket_name="test-bucket",
        raw_prefix="/artifacts/raw/",
        manifest_prefix="/state/downloads/",
        endpoint_url="http://127.0.0.1:9000",
        region_name="us-east-1",
        access_key_id="key",
        secret_access_key="secret",
        timeout_seconds=30,
        client=client,
    )

    assert storage.pdf_uri(DOCUMENT_ID, SHA256) == (
        f"s3://test-bucket/artifacts/raw/pdfs/{DOCUMENT_ID}/{SHA256}.pdf"
    )


@pytest.mark.parametrize(
    ("document_id", "sha256"),
    [("../escape", SHA256), (DOCUMENT_ID, "A" * 64), (DOCUMENT_ID, "abc")],
)
def test_pdf_uri_rejects_unsafe_identifiers(document_id: str, sha256: str) -> None:
    storage, _ = _storage()

    with pytest.raises(S3ConfigurationError):
        storage.pdf_uri(document_id, sha256)


def test_missing_objects_return_none() -> None:
    storage, client = _storage()

    assert asyncio.run(storage.get_pdf(DOCUMENT_ID, SHA256)) is None
    assert asyncio.run(storage.get_download_manifest(DOCUMENT_ID)) is None
    assert client.head_object_calls[0]["Key"] == PDF_KEY
    assert client.get_object_calls[0]["Key"] == LATEST_KEY


def test_get_pdf_returns_validated_server_metadata() -> None:
    storage, client = _storage()
    _seed_pdf(client)

    stored = asyncio.run(storage.get_pdf(DOCUMENT_ID, SHA256))

    assert stored is not None
    assert stored.uri == f"s3://test-bucket/{PDF_KEY}"
    assert stored.size == 9
    assert stored.crc32c == CRC32C
    assert stored.version_token == "existing-version"
    assert stored.etag == '"existing-etag"'


def test_upload_pdf_creates_immutable_object_with_if_none_match(tmp_path: Path) -> None:
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-test")
    storage, client = _storage()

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

    call = client.put_object_calls[0]
    assert call["Bucket"] == "test-bucket"
    assert call["Key"] == PDF_KEY
    assert call["IfNoneMatch"] == "*"
    assert call["ContentType"] == "application/pdf"
    assert call["ContentLength"] == 9
    expected_metadata = {
        "source_id": "fonte",
        "document_id": DOCUMENT_ID,
        "sha256": SHA256,
        "crc32c": CRC32C,
    }
    assert expected_metadata.items() <= call["Metadata"].items()
    assert stored.version_token == "version-1"
    assert stored.etag == client.objects[("test-bucket", PDF_KEY)].etag


def test_upload_pdf_accepts_equivalent_conditional_collision(tmp_path: Path) -> None:
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-test")
    storage, client = _storage()
    _seed_pdf(client)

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

    assert client.put_object_calls[0]["IfNoneMatch"] == "*"
    assert stored.version_token == "existing-version"
    assert stored.crc32c == CRC32C


def test_upload_pdf_rejects_divergent_conditional_collision(tmp_path: Path) -> None:
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-test")
    storage, client = _storage()
    _seed_pdf(client, crc32c="BBBBBB==")

    with pytest.raises(S3IntegrityError, match="CRC32C"):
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


def test_upload_manifest_creates_version_and_latest_with_if_none_match() -> None:
    manifest = _manifest()
    storage, client = _storage()

    asyncio.run(storage.upload_download_manifest(manifest))

    version_call, latest_call = client.put_object_calls
    assert version_call["Key"] == VERSION_KEY
    assert version_call["IfNoneMatch"] == "*"
    assert latest_call["Key"] == LATEST_KEY
    assert latest_call["IfNoneMatch"] == "*"
    assert "IfMatch" not in latest_call
    assert (
        DownloadManifest.model_validate_json(client.objects[("test-bucket", VERSION_KEY)].body)
        == manifest
    )
    assert client.objects[("test-bucket", LATEST_KEY)].body == (
        client.objects[("test-bucket", VERSION_KEY)].body
    )


def test_upload_manifest_retries_transient_version_conflict() -> None:
    manifest = _manifest()
    storage, client = _storage()
    client.fail_next_put(key=VERSION_KEY)

    asyncio.run(storage.upload_download_manifest(manifest))

    version_calls = [call for call in client.put_object_calls if call["Key"] == VERSION_KEY]
    assert len(version_calls) == 2
    assert all(call["IfNoneMatch"] == "*" for call in version_calls)


def test_upload_manifest_updates_latest_with_exact_if_match_token() -> None:
    previous = _manifest()
    refreshed = previous.model_copy(
        update={"downloaded_at": previous.downloaded_at + timedelta(seconds=1)}
    )
    storage, client = _storage()
    client.seed(
        key=LATEST_KEY,
        body=previous.model_dump_json().encode(),
        content_type="application/json; charset=utf-8",
        etag='"latest-etag-1"',
    )

    asyncio.run(
        storage.upload_download_manifest(
            refreshed,
            expected_latest_version_token='"latest-etag-1"',
        )
    )

    latest_call = next(call for call in client.put_object_calls if call["Key"] == LATEST_KEY)
    assert latest_call["IfMatch"] == '"latest-etag-1"'
    assert "IfNoneMatch" not in latest_call
    assert client.objects[("test-bucket", LATEST_KEY)].body == (
        refreshed.model_dump_json().encode()
    )


def test_immutable_manifest_collision_rejects_another_artifact() -> None:
    manifest = _manifest()
    divergent = manifest.model_copy(update={"storage_crc32c": "BBBBBB=="})
    storage, client = _storage()
    client.seed(
        key=VERSION_KEY,
        body=divergent.model_dump_json().encode(),
        content_type="application/json; charset=utf-8",
    )

    with pytest.raises(S3IntegrityError, match="imut"):
        asyncio.run(storage.upload_download_manifest(manifest))


@pytest.mark.parametrize(
    ("code", "status"),
    [("PreconditionFailed", 412), ("ConditionalRequestConflict", 409)],
)
def test_concurrent_latest_update_converges_for_identical_payload(
    code: str,
    status: int,
) -> None:
    manifest = _manifest()
    storage, client = _storage()
    client.seed(
        key=LATEST_KEY,
        body=manifest.model_dump_json().encode(),
        content_type="application/json; charset=utf-8",
        etag='"winner-etag"',
    )
    if status == 409:
        client.fail_next_put(key=LATEST_KEY, code=code, status=status)

    asyncio.run(
        storage.upload_download_manifest(
            manifest,
            expected_latest_version_token=('"winner-etag"' if status == 409 else '"stale-etag"'),
        )
    )

    assert client.objects[("test-bucket", LATEST_KEY)].body == (manifest.model_dump_json().encode())


def test_concurrent_latest_update_rejects_divergent_winner() -> None:
    requested = _manifest()
    winner = requested.model_copy(
        update={"downloaded_at": requested.downloaded_at + timedelta(seconds=1)}
    )
    storage, client = _storage()
    client.seed(
        key=LATEST_KEY,
        body=winner.model_dump_json().encode(),
        content_type="application/json; charset=utf-8",
        etag='"winner-etag"',
    )

    with pytest.raises(S3IntegrityError, match="concorrentemente"):
        asyncio.run(
            storage.upload_download_manifest(
                requested,
                expected_latest_version_token='"stale-etag"',
            )
        )

    assert client.objects[("test-bucket", LATEST_KEY)].body == (winner.model_dump_json().encode())


def test_get_download_manifest_returns_payload_and_etag_cas_token() -> None:
    manifest = _manifest()
    storage, client = _storage()
    client.seed(
        key=LATEST_KEY,
        body=manifest.model_dump_json().encode(),
        content_type="application/json; charset=utf-8",
        etag='"latest-etag"',
        version_id="latest-version-id",
    )

    state = asyncio.run(storage.get_download_manifest(DOCUMENT_ID))

    assert state is not None
    assert state.manifest == manifest
    assert state.version_token == '"latest-etag"'


def test_download_pdf_materializes_exact_manifest_version(tmp_path: Path) -> None:
    manifest = _manifest(content_length=9, storage_crc32c=CRC32C)
    storage, client = _storage()
    client.seed(
        key=PDF_KEY,
        body=b"%PDF-test",
        content_type="application/pdf",
        metadata={"document_id": DOCUMENT_ID, "sha256": SHA256, "crc32c": CRC32C},
        etag=manifest.storage_etag or '"pdf-etag"',
        version_id=manifest.storage_version_token,
    )
    destination = tmp_path / "downloaded.pdf"

    stored = asyncio.run(storage.download_pdf(manifest, destination))

    assert destination.read_bytes() == b"%PDF-test"
    assert stored.version_token == manifest.storage_version_token
    call = client.get_object_calls[-1]
    assert call["VersionId"] == manifest.storage_version_token
    assert call["IfMatch"] == manifest.storage_etag


def test_generic_artifact_is_immutable_and_latest_can_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "pages.jsonl"
    path.write_bytes(b'{"page":1}\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    storage, client = _storage()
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
    immutable_calls = [call for call in client.put_object_calls if call["Key"] == key]
    assert all(call["IfNoneMatch"] == "*" for call in immutable_calls)
    latest_call = next(call for call in client.put_object_calls if call["Key"] == latest_key)
    assert "IfNoneMatch" not in latest_call
    assert asyncio.run(storage.read_artifact(key, max_size_bytes=100)) == path.read_bytes()
    downloaded = tmp_path / "downloaded.jsonl"
    downloaded_state = asyncio.run(storage.download_artifact(key, downloaded))
    assert downloaded.read_bytes() == path.read_bytes()
    assert downloaded_state.sha256 == digest


def test_generic_artifact_rejects_divergent_collision(tmp_path: Path) -> None:
    requested = tmp_path / "requested.jsonl"
    requested.write_bytes(b"requested\n")
    digest = hashlib.sha256(requested.read_bytes()).hexdigest()
    key = "processed/pages/document/hash/v1/pages.jsonl"
    storage, client = _storage()
    client.seed(
        key=key,
        body=b"existing\n",
        content_type="application/x-ndjson",
        metadata={"sha256": hashlib.sha256(b"existing\n").hexdigest()},
    )

    with pytest.raises(S3IntegrityError, match="diverge"):
        asyncio.run(
            storage.upload_artifact(
                key=key,
                path=requested,
                content_type="application/x-ndjson",
                sha256=digest,
            )
        )
