from __future__ import annotations

import base64
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import google_crc32c
import pymupdf

from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.storage.base import (
    StoredArtifact,
    StoredDownloadManifest,
    StoredPdf,
)

DOCUMENT_ID = "fonte-0123456789abcdef"


def create_pdf(
    path: Path,
    texts: list[str | None],
    *,
    labels: list[dict[str, Any]] | None = None,
) -> bytes:
    document = pymupdf.open()
    try:
        for text in texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        if labels is not None:
            document.set_page_labels(labels)
        document.save(path)
    finally:
        document.close()
    return path.read_bytes()


def crc32c(payload: bytes) -> str:
    checksum = google_crc32c.Checksum(payload)
    return base64.b64encode(checksum.digest()).decode("ascii")


def download_manifest(payload: bytes, **updates: Any) -> DownloadManifest:
    sha256 = hashlib.sha256(payload).hexdigest()
    instant = datetime(2026, 8, 1, 12, tzinfo=UTC)
    values: dict[str, Any] = {
        "schema_version": 2,
        "source_id": "fonte",
        "document_id": DOCUMENT_ID,
        "title": "Documento de teste",
        "publisher": "ICMBio",
        "source_page_url": "https://www.gov.br/icmbio/pagina",
        "pdf_url": "https://www.gov.br/icmbio/documento.pdf",
        "resolved_pdf_url": "https://www.gov.br/icmbio/documento.pdf",
        "category": "teste",
        "volume": None,
        "storage_provider": "s3",
        "storage_uri": f"s3://test-bucket/raw/pdfs/{DOCUMENT_ID}/{sha256}.pdf",
        "storage_version_token": "pdf-version-1",
        "storage_etag": '"pdf-etag"',
        "storage_crc32c": crc32c(payload),
        "sha256": sha256,
        "content_length": len(payload),
        "etag": '"source-etag"',
        "last_modified": "Sat, 01 Aug 2026 12:00:00 GMT",
        "downloaded_at": instant,
        "discovered_at": instant,
    }
    values.update(updates)
    return DownloadManifest.model_validate(values)


class MemoryArtifactStorage:
    def __init__(self, manifest: DownloadManifest, pdf: bytes) -> None:
        self.manifest = manifest
        self.pdf = pdf
        self.objects: dict[str, bytes] = {}
        self.content_types: dict[str, str] = {}
        self.sha256s: dict[str, str] = {}
        self.uploads: list[tuple[str, bool]] = []
        self.download_count = 0

    async def get_download_manifest(self, document_id: str) -> StoredDownloadManifest | None:
        if document_id != self.manifest.document_id:
            return None
        return StoredDownloadManifest(self.manifest, "manifest-version")

    async def get_pdf(self, document_id: str, sha256: str) -> StoredPdf | None:
        if document_id != self.manifest.document_id or sha256 != self.manifest.sha256:
            return None
        return self._stored_pdf()

    def pdf_uri(self, document_id: str, sha256: str) -> str:
        return f"s3://test-bucket/raw/pdfs/{document_id}/{sha256}.pdf"

    async def upload_pdf(self, **_kwargs: Any) -> StoredPdf:
        return self._stored_pdf()

    async def upload_download_manifest(
        self,
        manifest: DownloadManifest,
        *,
        expected_latest_version_token: str | None = None,
    ) -> None:
        del manifest, expected_latest_version_token

    async def download_pdf(self, manifest: DownloadManifest, destination: Path) -> StoredPdf:
        assert manifest == self.manifest
        self.download_count += 1
        destination.write_bytes(self.pdf)
        return self._stored_pdf()

    async def get_artifact(self, key: str) -> StoredArtifact | None:
        payload = self.objects.get(key)
        if payload is None:
            return None
        return StoredArtifact(
            provider="s3",
            key=key,
            uri=f"s3://test-bucket/{key}",
            size=len(payload),
            sha256=self.sha256s.get(key),
            version_token=f"version-{len(self.uploads)}",
            etag=f'"etag-{len(payload)}"',
            content_type=self.content_types[key],
        )

    async def read_artifact(self, key: str, *, max_size_bytes: int) -> bytes | None:
        payload = self.objects.get(key)
        if payload is not None and len(payload) > max_size_bytes:
            raise RuntimeError("too large")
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
        payload = path.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == sha256
        self.uploads.append((key, overwrite))
        existing = self.objects.get(key)
        if existing is not None and not overwrite:
            if len(existing) != len(payload) or hashlib.sha256(existing).hexdigest() != sha256:
                raise RuntimeError("immutable divergence")
        else:
            self.objects[key] = payload
            self.content_types[key] = content_type
            self.sha256s[key] = sha256
        stored = await self.get_artifact(key)
        assert stored is not None
        return stored

    def _stored_pdf(self) -> StoredPdf:
        return StoredPdf(
            provider="s3",
            uri=self.manifest.storage_uri,
            size=len(self.pdf),
            crc32c=self.manifest.storage_crc32c,
            version_token=self.manifest.storage_version_token,
            etag=self.manifest.storage_etag,
        )
