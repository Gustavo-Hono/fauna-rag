"""Armazenamento S3 compatível com MinIO e AWS."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from fauna_rag_scraper.downloading.models import (
    DownloadManifest,
    parse_download_manifest,
)
from fauna_rag_scraper.storage.base import StoredArtifact, StoredDownloadManifest, StoredPdf

_SAFE_SEGMENT = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}
_PRECONDITION_CODES = {
    "409",
    "412",
    "ConditionalRequestConflict",
    "PreconditionFailed",
}
_PUT_ATTEMPTS = 3


class S3ConfigurationError(ValueError):
    """Bucket, prefixo ou identificador incompatível com a política."""


class S3IntegrityError(RuntimeError):
    """Objeto existente ou enviado não corresponde ao artefato local."""


class S3ArtifactStorage:
    """Armazena PDFs imutáveis e manifestos com CAS sobre a API S3."""

    def __init__(
        self,
        *,
        bucket_name: str,
        raw_prefix: str,
        manifest_prefix: str,
        endpoint_url: str | None,
        region_name: str,
        access_key_id: str | None,
        secret_access_key: str | None,
        timeout_seconds: float,
        addressing_style: str = "path",
        verify_tls: bool = True,
        client: Any | None = None,
    ) -> None:
        if not bucket_name or bucket_name.startswith(("s3://", "gs://")) or "/" in bucket_name:
            raise S3ConfigurationError("STORAGE_BUCKET deve conter somente o nome do bucket")
        if addressing_style not in {"auto", "path", "virtual"}:
            raise S3ConfigurationError("S3_ADDRESSING_STYLE inválido")

        self._bucket_name = bucket_name
        self._raw_prefix = _normalize_prefix(raw_prefix)
        self._manifest_prefix = _normalize_prefix(manifest_prefix)
        self._timeout_seconds = timeout_seconds
        self._client = client or boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region_name,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            verify=verify_tls,
            config=Config(
                signature_version="s3v4",
                connect_timeout=timeout_seconds,
                read_timeout=timeout_seconds,
                retries={"mode": "standard", "total_max_attempts": 4},
                s3={"addressing_style": addressing_style},
            ),
        )

    async def get_download_manifest(
        self,
        document_id: str,
    ) -> StoredDownloadManifest | None:
        _validate_segment(document_id)
        return await asyncio.to_thread(self._get_download_manifest, document_id)

    def _get_download_manifest(
        self,
        document_id: str,
    ) -> StoredDownloadManifest | None:
        result = self._get_object(self._latest_manifest_key(document_id))
        if result is None:
            return None
        payload, response = result
        manifest = _parse_manifest(payload)
        if manifest.document_id != document_id:
            raise S3IntegrityError("latest.json pertence a outro document_id")
        if manifest.storage_provider != "s3":
            raise S3IntegrityError("latest.json pertence a outro provider")
        if manifest.storage_uri != self.pdf_uri(document_id, manifest.sha256):
            raise S3IntegrityError("latest.json aponta para uma URI S3 inesperada")
        etag = _required_etag(response)
        return StoredDownloadManifest(manifest=manifest, version_token=etag)

    async def get_pdf(self, document_id: str, sha256: str) -> StoredPdf | None:
        _validate_segment(document_id)
        _validate_sha256(sha256)
        return await asyncio.to_thread(self._get_pdf, document_id, sha256)

    def _get_pdf(self, document_id: str, sha256: str) -> StoredPdf | None:
        try:
            response = self._client.head_object(
                Bucket=self._bucket_name,
                Key=self._pdf_key(document_id, sha256),
            )
        except ClientError as error:
            if _is_not_found(error):
                return None
            raise
        return self._validated_stored_pdf(
            response,
            document_id=document_id,
            sha256=sha256,
        )

    def pdf_uri(self, document_id: str, sha256: str) -> str:
        _validate_segment(document_id)
        _validate_sha256(sha256)
        return f"s3://{self._bucket_name}/{self._pdf_key(document_id, sha256)}"

    async def upload_pdf(
        self,
        *,
        document_id: str,
        sha256: str,
        crc32c: str,
        content_length: int,
        path: Path,
        metadata: dict[str, str],
    ) -> StoredPdf:
        _validate_segment(document_id)
        _validate_sha256(sha256)
        operation = asyncio.create_task(
            asyncio.to_thread(
                self._upload_pdf,
                document_id,
                sha256,
                crc32c,
                content_length,
                path,
                metadata,
            )
        )
        try:
            return await asyncio.shield(operation)
        except asyncio.CancelledError:
            try:
                await operation
            except Exception:
                pass
            raise

    def _upload_pdf(
        self,
        document_id: str,
        sha256: str,
        crc32c: str,
        content_length: int,
        path: Path,
        metadata: dict[str, str],
    ) -> StoredPdf:
        if content_length <= 0 or path.stat().st_size != content_length:
            raise S3IntegrityError("tamanho do arquivo local é inválido")

        object_metadata = {
            **metadata,
            "document_id": document_id,
            "sha256": sha256,
            "crc32c": crc32c,
        }
        key = self._pdf_key(document_id, sha256)

        for attempt in range(_PUT_ATTEMPTS):
            try:
                with path.open("rb") as body:
                    self._client.put_object(
                        Bucket=self._bucket_name,
                        Key=key,
                        Body=body,
                        ContentLength=content_length,
                        ContentType="application/pdf",
                        Metadata=object_metadata,
                        IfNoneMatch="*",
                    )
                break
            except ClientError as error:
                if not _is_precondition(error):
                    raise
                existing = self._get_pdf(document_id, sha256)
                if existing is not None:
                    return self._validate_expected_pdf(
                        existing,
                        expected_size=content_length,
                        expected_crc32c=crc32c,
                    )
                if _error_status(error) != 409 or attempt + 1 == _PUT_ATTEMPTS:
                    raise S3IntegrityError("upload condicional do PDF não convergiu") from error
                time.sleep(0.05 * (attempt + 1))

        stored = self._get_pdf(document_id, sha256)
        if stored is None:
            raise S3IntegrityError("PDF não foi encontrado após o upload")
        return self._validate_expected_pdf(
            stored,
            expected_size=content_length,
            expected_crc32c=crc32c,
        )

    async def upload_download_manifest(
        self,
        manifest: DownloadManifest,
        *,
        expected_latest_version_token: str | None = None,
    ) -> None:
        await asyncio.to_thread(
            self._upload_download_manifest,
            manifest,
            expected_latest_version_token,
        )

    async def download_pdf(self, manifest: DownloadManifest, destination: Path) -> StoredPdf:
        operation = asyncio.create_task(
            asyncio.to_thread(self._download_pdf, manifest, destination)
        )
        try:
            return await asyncio.shield(operation)
        except asyncio.CancelledError:
            try:
                await operation
            except Exception:
                pass
            raise

    def _download_pdf(self, manifest: DownloadManifest, destination: Path) -> StoredPdf:
        if manifest.storage_provider != "s3":
            raise S3IntegrityError("manifesto pertence a outro provider")
        expected_uri = self.pdf_uri(manifest.document_id, manifest.sha256)
        if manifest.storage_uri != expected_uri:
            raise S3IntegrityError("manifesto aponta para uma URI S3 inesperada")
        request: dict[str, Any] = {
            "Bucket": self._bucket_name,
            "Key": self._pdf_key(manifest.document_id, manifest.sha256),
        }
        if manifest.storage_etag:
            request["IfMatch"] = manifest.storage_etag
        if manifest.storage_version_token != manifest.storage_etag:
            request["VersionId"] = manifest.storage_version_token
        response = self._client.get_object(**request)
        stored = self._validated_stored_pdf(
            response,
            document_id=manifest.document_id,
            sha256=manifest.sha256,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        body = response["Body"]
        try:
            with destination.open("wb") as output:
                while chunk := body.read(1024 * 1024):
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        finally:
            body.close()
        return stored

    async def get_artifact(self, key: str) -> StoredArtifact | None:
        _validate_artifact_key(key)
        return await asyncio.to_thread(self._get_artifact, key)

    def _get_artifact(self, key: str) -> StoredArtifact | None:
        try:
            response = self._client.head_object(Bucket=self._bucket_name, Key=key)
        except ClientError as error:
            if _is_not_found(error):
                return None
            raise
        return self._stored_artifact(key, response)

    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        _validate_artifact_key(key)
        operation = asyncio.create_task(
            asyncio.to_thread(self._download_artifact, key, destination)
        )
        try:
            return await asyncio.shield(operation)
        except asyncio.CancelledError:
            try:
                await operation
            except Exception:
                pass
            raise

    def _download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        try:
            response = self._client.get_object(Bucket=self._bucket_name, Key=key)
        except ClientError as error:
            if _is_not_found(error):
                raise S3IntegrityError("artefato não foi encontrado") from error
            raise
        stored = self._stored_artifact(key, response)
        destination.parent.mkdir(parents=True, exist_ok=True)
        body = response["Body"]
        try:
            with destination.open("wb") as output:
                while chunk := body.read(1024 * 1024):
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        finally:
            body.close()
        return stored

    async def read_artifact(self, key: str, *, max_size_bytes: int) -> bytes | None:
        _validate_artifact_key(key)
        if max_size_bytes <= 0:
            raise S3ConfigurationError("limite de leitura deve ser positivo")
        return await asyncio.to_thread(self._read_artifact, key, max_size_bytes)

    def _read_artifact(self, key: str, max_size_bytes: int) -> bytes | None:
        try:
            response = self._client.get_object(Bucket=self._bucket_name, Key=key)
        except ClientError as error:
            if _is_not_found(error):
                return None
            raise
        size = response.get("ContentLength")
        body = response["Body"]
        try:
            if not isinstance(size, int) or size < 0 or size > max_size_bytes:
                raise S3IntegrityError("artefato excede o limite de leitura")
            payload = body.read(max_size_bytes + 1)
        finally:
            body.close()
        if not isinstance(payload, bytes) or len(payload) != size or len(payload) > max_size_bytes:
            raise S3IntegrityError("corpo do artefato S3 é inválido")
        return payload

    async def upload_artifact(
        self,
        *,
        key: str,
        path: Path,
        content_type: str,
        sha256: str,
        overwrite: bool = False,
    ) -> StoredArtifact:
        _validate_artifact_key(key)
        _validate_sha256(sha256)
        operation = asyncio.create_task(
            asyncio.to_thread(
                self._upload_artifact,
                key,
                path,
                content_type,
                sha256,
                overwrite,
            )
        )
        try:
            return await asyncio.shield(operation)
        except asyncio.CancelledError:
            try:
                await operation
            except Exception:
                pass
            raise

    def _upload_artifact(
        self,
        key: str,
        path: Path,
        content_type: str,
        sha256: str,
        overwrite: bool,
    ) -> StoredArtifact:
        size = path.stat().st_size
        if size <= 0 or _sha256_file(path) != sha256:
            raise S3IntegrityError("arquivo local genérico é inválido")
        request: dict[str, Any] = {
            "Bucket": self._bucket_name,
            "Key": key,
            "ContentLength": size,
            "ContentType": content_type,
            "Metadata": {"sha256": sha256},
        }
        if not overwrite:
            request["IfNoneMatch"] = "*"
        try:
            with path.open("rb") as body:
                self._client.put_object(Body=body, **request)
        except ClientError as error:
            if overwrite or not _is_precondition(error):
                raise
            existing = self._get_artifact(key)
            if existing is None:
                raise S3IntegrityError("artefato imutável não apareceu após conflito") from error
            if existing.size != size or existing.sha256 != sha256:
                raise S3IntegrityError("artefato imutável remoto diverge do local") from error
            return existing
        stored = self._get_artifact(key)
        if stored is None:
            raise S3IntegrityError("artefato não foi encontrado após upload")
        if stored.size != size or stored.sha256 != sha256:
            raise S3IntegrityError("artefato enviado diverge do arquivo local")
        return stored

    def _upload_download_manifest(
        self,
        manifest: DownloadManifest,
        expected_latest_version_token: str | None,
    ) -> None:
        if manifest.storage_provider != "s3":
            raise S3IntegrityError("manifesto pertence a outro provider")
        expected_uri = self.pdf_uri(manifest.document_id, manifest.sha256)
        if manifest.storage_uri != expected_uri:
            raise S3IntegrityError("manifesto aponta para uma URI S3 inesperada")

        payload = manifest.model_dump_json().encode("utf-8")
        version_key = self._version_manifest_key(
            manifest.document_id,
            manifest.sha256,
        )
        self._put_immutable_manifest(
            key=version_key,
            payload=payload,
            manifest=manifest,
        )

        latest_key = self._latest_manifest_key(manifest.document_id)
        try:
            self._put_json(
                key=latest_key,
                payload=payload,
                if_none_match=expected_latest_version_token is None,
                if_match=expected_latest_version_token,
            )
        except ClientError as error:
            if not (
                _is_precondition(error)
                or (expected_latest_version_token is not None and _is_not_found(error))
            ):
                raise
            current = self._get_object_after_conflict(latest_key)
            if current is not None and current[0] == payload:
                return
            if current is None:
                message = "latest.json desapareceu durante atualização concorrente"
            else:
                message = "latest.json foi atualizado concorrentemente"
            raise S3IntegrityError(message) from error

    def _put_immutable_manifest(
        self,
        *,
        key: str,
        payload: bytes,
        manifest: DownloadManifest,
    ) -> None:
        for attempt in range(_PUT_ATTEMPTS):
            try:
                self._put_json(
                    key=key,
                    payload=payload,
                    if_none_match=True,
                )
                return
            except ClientError as error:
                if not _is_precondition(error):
                    raise
                existing = (
                    self._get_object_after_conflict(key)
                    if _is_conditional_conflict(error)
                    else self._get_object(key)
                )
                if existing is not None:
                    existing_manifest = _parse_manifest(existing[0])
                    if not _same_immutable_artifact(existing_manifest, manifest):
                        raise S3IntegrityError(
                            "manifesto imutável aponta para outro artefato"
                        ) from error
                    return
                if not _is_conditional_conflict(error) or attempt + 1 == _PUT_ATTEMPTS:
                    raise S3IntegrityError(
                        "manifesto imutável não foi encontrado após conflito"
                    ) from error
                time.sleep(0.05 * (attempt + 1))

    def _put_json(
        self,
        *,
        key: str,
        payload: bytes,
        if_none_match: bool = False,
        if_match: str | None = None,
    ) -> dict[str, Any]:
        conditions: dict[str, str] = {}
        if if_none_match:
            conditions["IfNoneMatch"] = "*"
        if if_match is not None:
            conditions["IfMatch"] = if_match
        return self._client.put_object(
            Bucket=self._bucket_name,
            Key=key,
            Body=payload,
            ContentLength=len(payload),
            ContentType="application/json; charset=utf-8",
            **conditions,
        )

    def _get_object(
        self,
        key: str,
    ) -> tuple[bytes, dict[str, Any]] | None:
        try:
            response = self._client.get_object(
                Bucket=self._bucket_name,
                Key=key,
            )
        except ClientError as error:
            if _is_not_found(error):
                return None
            raise

        body = response["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
        if not isinstance(payload, bytes):
            raise S3IntegrityError("objeto S3 retornou corpo inválido")
        content_type = response.get("ContentType")
        if not isinstance(content_type, str) or not content_type.startswith("application/json"):
            raise S3IntegrityError("Content-Type do manifesto S3 é inválido")
        return payload, response

    def _get_object_after_conflict(
        self,
        key: str,
    ) -> tuple[bytes, dict[str, Any]] | None:
        for attempt in range(_PUT_ATTEMPTS):
            current = self._get_object(key)
            if current is not None:
                return current
            if attempt + 1 < _PUT_ATTEMPTS:
                time.sleep(0.05 * (attempt + 1))
        return None

    def _validated_stored_pdf(
        self,
        response: dict[str, Any],
        *,
        document_id: str,
        sha256: str,
    ) -> StoredPdf:
        metadata = {
            str(key).lower(): str(value)
            for key, value in dict(response.get("Metadata") or {}).items()
        }
        if metadata.get("document_id") != document_id or metadata.get("sha256") != sha256:
            raise S3IntegrityError("metadata do objeto S3 não corresponde ao documento")
        if response.get("ContentType") != "application/pdf":
            raise S3IntegrityError("Content-Type do objeto S3 é inválido")

        size = response.get("ContentLength")
        if not isinstance(size, int) or size <= 0:
            raise S3IntegrityError("tamanho do objeto S3 é inválido")
        crc32c = metadata.get("crc32c")
        if crc32c is None:
            raise S3IntegrityError("objeto S3 não possui CRC32C na metadata")

        etag = _required_etag(response)
        version_token = response.get("VersionId") or etag
        return StoredPdf(
            provider="s3",
            uri=self.pdf_uri(document_id, sha256),
            size=size,
            crc32c=crc32c,
            version_token=str(version_token),
            etag=etag,
        )

    def _stored_artifact(self, key: str, response: dict[str, Any]) -> StoredArtifact:
        size = response.get("ContentLength")
        content_type = response.get("ContentType")
        if not isinstance(size, int) or size <= 0:
            raise S3IntegrityError("tamanho do artefato S3 é inválido")
        if not isinstance(content_type, str) or not content_type:
            raise S3IntegrityError("Content-Type do artefato S3 é inválido")
        metadata = {
            str(name).lower(): str(value)
            for name, value in dict(response.get("Metadata") or {}).items()
        }
        etag = _required_etag(response)
        return StoredArtifact(
            provider="s3",
            key=key,
            uri=f"s3://{self._bucket_name}/{key}",
            size=size,
            sha256=metadata.get("sha256"),
            version_token=str(response.get("VersionId") or etag),
            etag=etag,
            content_type=content_type,
        )

    @staticmethod
    def _validate_expected_pdf(
        stored: StoredPdf,
        *,
        expected_size: int,
        expected_crc32c: str,
    ) -> StoredPdf:
        if stored.size != expected_size:
            raise S3IntegrityError("tamanho do objeto S3 diverge do arquivo local")
        if stored.crc32c != expected_crc32c:
            raise S3IntegrityError("CRC32C do objeto S3 diverge do arquivo local")
        return stored

    def _pdf_key(self, document_id: str, sha256: str) -> str:
        return f"{self._raw_prefix}/pdfs/{document_id}/{sha256}.pdf"

    def _version_manifest_key(self, document_id: str, sha256: str) -> str:
        return f"{self._manifest_prefix}/{document_id}/{sha256}.json"

    def _latest_manifest_key(self, document_id: str) -> str:
        return f"{self._manifest_prefix}/{document_id}/latest.json"


def _parse_manifest(payload: bytes) -> DownloadManifest:
    try:
        return parse_download_manifest(payload)
    except (TypeError, ValueError) as error:
        raise S3IntegrityError("manifesto S3 inválido") from error


def _same_immutable_artifact(
    existing: DownloadManifest,
    requested: DownloadManifest,
) -> bool:
    return (
        existing.schema_version == requested.schema_version
        and existing.source_id == requested.source_id
        and existing.document_id == requested.document_id
        and existing.sha256 == requested.sha256
        and existing.storage_provider == requested.storage_provider
        and existing.storage_uri == requested.storage_uri
        and existing.storage_version_token == requested.storage_version_token
        and existing.storage_etag == requested.storage_etag
        and existing.storage_crc32c == requested.storage_crc32c
        and existing.content_length == requested.content_length
        and existing.content_type == requested.content_type
    )


def _required_etag(response: dict[str, Any]) -> str:
    etag = response.get("ETag")
    if not isinstance(etag, str) or not etag:
        raise S3IntegrityError("objeto S3 não possui ETag")
    return etag


def _error_code(error: ClientError) -> str:
    return str(error.response.get("Error", {}).get("Code", ""))


def _error_status(error: ClientError) -> int | None:
    status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return int(status) if isinstance(status, int | str) and str(status).isdigit() else None


def _is_not_found(error: ClientError) -> bool:
    return _error_code(error) in _NOT_FOUND_CODES or _error_status(error) == 404


def _is_conditional_conflict(error: ClientError) -> bool:
    return (
        _error_code(error) in {"409", "ConditionalRequestConflict"} or _error_status(error) == 409
    )


def _is_precondition(error: ClientError) -> bool:
    return _error_code(error) in _PRECONDITION_CODES or _error_status(error) in {409, 412}


def _normalize_prefix(value: str) -> str:
    normalized = value.strip().strip("/")
    if not normalized or any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise S3ConfigurationError("prefixo S3 inválido")
    return normalized


def _validate_segment(value: str) -> None:
    if not _SAFE_SEGMENT.fullmatch(value):
        raise S3ConfigurationError("document_id inválido para chave S3")


def _validate_sha256(value: str) -> None:
    if not _SHA256.fullmatch(value):
        raise S3ConfigurationError("SHA-256 inválido")


def _validate_artifact_key(value: str) -> None:
    if (
        not value
        or value.startswith("/")
        or "\\" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise S3ConfigurationError("chave de artefato inválida")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
