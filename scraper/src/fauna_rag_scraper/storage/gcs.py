"""Implementação de artefatos no Google Cloud Storage."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any

from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage
from google.cloud.storage.retry import DEFAULT_RETRY_IF_GENERATION_SPECIFIED

from fauna_rag_scraper.downloading.models import DownloadManifest, parse_download_manifest
from fauna_rag_scraper.storage.base import (
    StoredArtifact,
    StoredDownloadManifest,
    StoredPdf,
)

_SAFE_SEGMENT = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$")
_UPLOAD_CHUNK_SIZE = 8 * 1024 * 1024
_CONDITIONAL_RETRY: Any = DEFAULT_RETRY_IF_GENERATION_SPECIFIED


class GcsConfigurationError(ValueError):
    """Bucket, prefixo ou identificador incompatível com a política."""


class GcsIntegrityError(RuntimeError):
    """Objeto existente ou enviado não corresponde ao artefato local."""


class GcsArtifactStorage:
    """Armazena PDFs por hash e manifestos versionados no GCS."""

    def __init__(
        self,
        *,
        bucket_name: str,
        raw_prefix: str,
        manifest_prefix: str,
        project: str | None,
        timeout_seconds: float,
        client: Any | None = None,
    ) -> None:
        if not bucket_name or bucket_name.startswith("gs://") or "/" in bucket_name:
            raise GcsConfigurationError("GCS_BUCKET deve conter somente o nome do bucket")

        self._client = client if client is not None else storage.Client(project=project)
        self._bucket = self._client.bucket(bucket_name)
        self._bucket_name = bucket_name
        self._raw_prefix = _normalize_prefix(raw_prefix)
        self._manifest_prefix = _normalize_prefix(manifest_prefix)
        self._timeout_seconds = max(1, math.ceil(timeout_seconds))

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
        try:
            blob = self._bucket.get_blob(
                self._latest_manifest_key(document_id),
                timeout=self._timeout_seconds,
            )
        except NotFound:
            return None
        if blob is None:
            return None

        remote_generation = blob.generation
        if remote_generation is None:
            raise GcsIntegrityError("latest.json não possui generation")
        generation = int(remote_generation)
        payload = blob.download_as_bytes(
            if_generation_match=generation,
            timeout=self._timeout_seconds,
            checksum="auto",
        )
        manifest = parse_download_manifest(payload)
        if manifest.document_id != document_id:
            raise GcsIntegrityError("latest.json pertence a outro document_id")
        if manifest.storage_provider != "gcs":
            raise GcsIntegrityError("latest.json pertence a outro provider")
        if manifest.storage_uri != self.pdf_uri(document_id, manifest.sha256):
            raise GcsIntegrityError("latest.json aponta para uma URI GCS inesperada")
        return StoredDownloadManifest(
            manifest=manifest,
            version_token=str(generation),
        )

    async def get_pdf(self, document_id: str, sha256: str) -> StoredPdf | None:
        _validate_segment(document_id)
        _validate_sha256(sha256)
        return await asyncio.to_thread(self._get_pdf, document_id, sha256)

    def _get_pdf(self, document_id: str, sha256: str) -> StoredPdf | None:
        blob = self._bucket.get_blob(
            self._pdf_key(document_id, sha256),
            timeout=self._timeout_seconds,
        )
        if blob is None:
            return None
        return self._validated_stored_pdf(
            blob,
            document_id=document_id,
            sha256=sha256,
        )

    def pdf_uri(self, document_id: str, sha256: str) -> str:
        _validate_segment(document_id)
        _validate_sha256(sha256)
        return f"gs://{self._bucket_name}/{self._pdf_key(document_id, sha256)}"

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
        blob = self._bucket.blob(self._pdf_key(document_id, sha256))
        blob.chunk_size = _UPLOAD_CHUNK_SIZE
        blob.metadata = {**metadata, "document_id": document_id, "sha256": sha256}
        try:
            blob.upload_from_filename(
                str(path),
                content_type="application/pdf",
                if_generation_match=0,
                checksum="crc32c",
                crc32c_checksum_value=crc32c,
                timeout=self._timeout_seconds,
                retry=_CONDITIONAL_RETRY,
            )
        except PreconditionFailed:
            blob.reload(timeout=self._timeout_seconds)

        return self._validated_stored_pdf(
            blob,
            document_id=document_id,
            sha256=sha256,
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
        if manifest.storage_provider != "gcs":
            raise GcsIntegrityError("manifesto pertence a outro provider")
        expected_uri = self.pdf_uri(manifest.document_id, manifest.sha256)
        if manifest.storage_uri != expected_uri:
            raise GcsIntegrityError("manifesto aponta para uma URI GCS inesperada")
        try:
            generation = int(manifest.storage_version_token)
        except ValueError as error:
            raise GcsIntegrityError("generation do PDF é inválida") from error
        blob = self._bucket.get_blob(
            self._pdf_key(manifest.document_id, manifest.sha256),
            generation=generation,
            timeout=self._timeout_seconds,
        )
        if blob is None:
            raise GcsIntegrityError("versão do PDF não foi encontrada")
        stored = self._validated_stored_pdf(
            blob,
            document_id=manifest.document_id,
            sha256=manifest.sha256,
            expected_size=manifest.content_length,
            expected_crc32c=manifest.storage_crc32c,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(
            str(destination),
            if_generation_match=generation,
            timeout=self._timeout_seconds,
            checksum="auto",
        )
        with destination.open("rb") as output:
            os.fsync(output.fileno())
        return stored

    async def get_artifact(self, key: str) -> StoredArtifact | None:
        _validate_artifact_key(key)
        return await asyncio.to_thread(self._get_artifact, key)

    def _get_artifact(self, key: str) -> StoredArtifact | None:
        blob = self._bucket.get_blob(key, timeout=self._timeout_seconds)
        if blob is None:
            return None
        return self._stored_artifact(key, blob)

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
        blob = self._bucket.get_blob(key, timeout=self._timeout_seconds)
        if blob is None:
            raise GcsIntegrityError("artefato não foi encontrado")
        stored = self._stored_artifact(key, blob)
        destination.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(
            str(destination),
            if_generation_match=int(stored.version_token),
            timeout=self._timeout_seconds,
            checksum="auto",
        )
        with destination.open("rb") as output:
            os.fsync(output.fileno())
        return stored

    async def read_artifact(self, key: str, *, max_size_bytes: int) -> bytes | None:
        _validate_artifact_key(key)
        if max_size_bytes <= 0:
            raise GcsConfigurationError("limite de leitura deve ser positivo")
        return await asyncio.to_thread(self._read_artifact, key, max_size_bytes)

    def _read_artifact(self, key: str, max_size_bytes: int) -> bytes | None:
        blob = self._bucket.get_blob(key, timeout=self._timeout_seconds)
        if blob is None:
            return None
        if blob.size is None or int(blob.size) < 0 or int(blob.size) > max_size_bytes:
            raise GcsIntegrityError("artefato excede o limite de leitura")
        if blob.generation is None:
            raise GcsIntegrityError("artefato não possui generation")
        payload = blob.download_as_bytes(
            if_generation_match=int(blob.generation),
            timeout=self._timeout_seconds,
            checksum="auto",
        )
        if len(payload) != int(blob.size) or len(payload) > max_size_bytes:
            raise GcsIntegrityError("corpo do artefato GCS é inválido")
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
            raise GcsIntegrityError("arquivo local genérico é inválido")
        blob = self._bucket.blob(key)
        blob.chunk_size = _UPLOAD_CHUNK_SIZE
        blob.metadata = {"sha256": sha256}
        options: dict[str, Any] = {
            "content_type": content_type,
            "checksum": "auto",
            "timeout": self._timeout_seconds,
        }
        if not overwrite:
            options["if_generation_match"] = 0
            options["retry"] = _CONDITIONAL_RETRY
        try:
            blob.upload_from_filename(str(path), **options)
        except PreconditionFailed as error:
            if overwrite:
                raise
            existing_blob = self._bucket.get_blob(key, timeout=self._timeout_seconds)
            if existing_blob is None:
                raise GcsIntegrityError("artefato imutável não apareceu após conflito") from error
            existing = self._stored_artifact(key, existing_blob)
            if existing.size != size or existing.sha256 != sha256:
                raise GcsIntegrityError("artefato imutável remoto diverge do local") from error
            return existing
        stored_blob = self._bucket.get_blob(key, timeout=self._timeout_seconds) or blob
        stored = self._stored_artifact(key, stored_blob)
        if stored.size != size or stored.sha256 != sha256:
            raise GcsIntegrityError("artefato enviado diverge do arquivo local")
        return stored

    def _upload_download_manifest(
        self,
        manifest: DownloadManifest,
        expected_latest_version_token: str | None = None,
    ) -> None:
        payload = manifest.model_dump_json().encode("utf-8")
        version_blob = self._bucket.blob(
            self._version_manifest_key(manifest.document_id, manifest.sha256)
        )
        try:
            version_blob.upload_from_string(
                payload,
                content_type="application/json; charset=utf-8",
                if_generation_match=0,
                checksum="crc32c",
                timeout=self._timeout_seconds,
                retry=_CONDITIONAL_RETRY,
            )
        except PreconditionFailed as error:
            existing_payload = version_blob.download_as_bytes(
                timeout=self._timeout_seconds,
                checksum="auto",
            )
            existing = parse_download_manifest(existing_payload)
            if (
                existing.schema_version != manifest.schema_version
                or existing.source_id != manifest.source_id
                or existing.document_id != manifest.document_id
                or existing.sha256 != manifest.sha256
                or existing.storage_provider != manifest.storage_provider
                or existing.storage_uri != manifest.storage_uri
                or existing.storage_version_token != manifest.storage_version_token
                or existing.storage_etag != manifest.storage_etag
                or existing.storage_crc32c != manifest.storage_crc32c
                or existing.content_length != manifest.content_length
                or existing.content_type != manifest.content_type
            ):
                raise GcsIntegrityError("manifesto imutável aponta para outro artefato") from error

        latest_key = self._latest_manifest_key(manifest.document_id)
        latest_blob = self._bucket.blob(latest_key)
        generation = _generation_precondition(expected_latest_version_token)
        try:
            latest_blob.upload_from_string(
                payload,
                content_type="application/json; charset=utf-8",
                if_generation_match=generation,
                checksum="crc32c",
                timeout=self._timeout_seconds,
                retry=_CONDITIONAL_RETRY,
            )
        except PreconditionFailed as error:
            current_blob = self._bucket.get_blob(
                latest_key,
                timeout=self._timeout_seconds,
            )
            if current_blob is None:
                raise GcsIntegrityError(
                    "latest.json desapareceu durante atualização concorrente"
                ) from error
            remote_generation = current_blob.generation
            if remote_generation is None:
                raise GcsIntegrityError("latest.json não possui generation") from error
            current = current_blob.download_as_bytes(
                if_generation_match=int(remote_generation),
                timeout=self._timeout_seconds,
                checksum="auto",
            )
            if current == payload:
                return
            raise GcsIntegrityError("latest.json foi atualizado concorrentemente") from error

    def _validated_stored_pdf(
        self,
        blob: Any,
        *,
        document_id: str,
        sha256: str,
        expected_size: int | None = None,
        expected_crc32c: str | None = None,
    ) -> StoredPdf:
        metadata = blob.metadata or {}
        if metadata.get("document_id") != document_id or metadata.get("sha256") != sha256:
            raise GcsIntegrityError("metadata do objeto GCS não corresponde ao documento")
        if blob.content_type != "application/pdf":
            raise GcsIntegrityError("Content-Type do objeto GCS é inválido")
        if blob.size is None or int(blob.size) <= 0:
            raise GcsIntegrityError("tamanho do objeto GCS é inválido")
        if blob.crc32c is None:
            raise GcsIntegrityError("objeto GCS não possui CRC32C")
        if blob.generation is None:
            raise GcsIntegrityError("objeto GCS não possui generation")
        if expected_size is not None and int(blob.size) != expected_size:
            raise GcsIntegrityError("tamanho do objeto GCS diverge do arquivo local")
        if expected_crc32c is not None and blob.crc32c != expected_crc32c:
            raise GcsIntegrityError("CRC32C do objeto GCS diverge do arquivo local")

        return StoredPdf(
            provider="gcs",
            uri=self.pdf_uri(document_id, sha256),
            size=int(blob.size),
            crc32c=str(blob.crc32c),
            version_token=str(blob.generation),
            etag=str(blob.etag) if blob.etag is not None else None,
        )

    def _stored_artifact(self, key: str, blob: Any) -> StoredArtifact:
        if blob.size is None or int(blob.size) <= 0:
            raise GcsIntegrityError("tamanho do artefato GCS é inválido")
        if blob.generation is None:
            raise GcsIntegrityError("artefato GCS não possui generation")
        if not blob.content_type:
            raise GcsIntegrityError("artefato GCS não possui Content-Type")
        metadata = blob.metadata or {}
        return StoredArtifact(
            provider="gcs",
            key=key,
            uri=f"gs://{self._bucket_name}/{key}",
            size=int(blob.size),
            sha256=str(metadata["sha256"]) if metadata.get("sha256") else None,
            version_token=str(blob.generation),
            etag=str(blob.etag) if blob.etag is not None else None,
            content_type=str(blob.content_type),
        )

    def _pdf_key(self, document_id: str, sha256: str) -> str:
        return f"{self._raw_prefix}/pdfs/{document_id}/{sha256}.pdf"

    def _version_manifest_key(self, document_id: str, sha256: str) -> str:
        return f"{self._manifest_prefix}/{document_id}/{sha256}.json"

    def _latest_manifest_key(self, document_id: str) -> str:
        return f"{self._manifest_prefix}/{document_id}/latest.json"


def _generation_precondition(version_token: str | None) -> int:
    if version_token is None:
        return 0
    try:
        generation = int(version_token)
    except ValueError as error:
        raise GcsIntegrityError("token de versão GCS inválido") from error
    if generation <= 0:
        raise GcsIntegrityError("token de versão GCS inválido")
    return generation


def _normalize_prefix(value: str) -> str:
    normalized = value.strip().strip("/")
    if not normalized or any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise GcsConfigurationError("prefixo GCS inválido")
    return normalized


def _validate_segment(value: str) -> None:
    if not _SAFE_SEGMENT.fullmatch(value):
        raise GcsConfigurationError("document_id inválido para chave GCS")


def _validate_sha256(value: str) -> None:
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise GcsConfigurationError("SHA-256 inválido")


def _validate_artifact_key(value: str) -> None:
    if (
        not value
        or value.startswith("/")
        or "\\" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise GcsConfigurationError("chave de artefato inválida")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
