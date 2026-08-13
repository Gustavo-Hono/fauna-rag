from __future__ import annotations

import base64
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import google_crc32c
import pymupdf

from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.extraction.models import ExtractedPage, ExtractionManifest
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


def extracted_pages_payload(pages: list[ExtractedPage]) -> bytes:
    return ("".join(f"{page.model_dump_json()}\n" for page in pages)).encode("utf-8")


def extraction_manifest(
    download: DownloadManifest,
    pages: list[ExtractedPage],
    *,
    pages_key: str | None = None,
) -> ExtractionManifest:
    payload = extracted_pages_payload(pages)
    key = pages_key or (f"processed/pages/{download.document_id}/{download.sha256}/v1/pages.jsonl")
    instant = datetime(2026, 8, 1, 13, tzinfo=UTC)
    failed = sum(page.extraction_status == "failed" for page in pages)
    return ExtractionManifest(
        source_id=download.source_id,
        document_id=download.document_id,
        document_sha256=download.sha256,
        title=download.title,
        publisher=download.publisher,
        source_page_url=download.source_page_url,
        pdf_url=download.pdf_url,
        pdf_storage_provider=download.storage_provider,
        pdf_storage_uri=download.storage_uri,
        pdf_storage_version_token=download.storage_version_token,
        pdf_storage_etag=download.storage_etag,
        pdf_storage_crc32c=download.storage_crc32c,
        pdf_content_length=download.content_length,
        extraction_version="v1",
        status="completed_with_errors" if failed else "completed",
        total_pages=len(pages),
        successful_pages=sum(page.extraction_status == "ok" for page in pages),
        empty_pages=sum(page.extraction_status == "possible_scanned_page" for page in pages),
        failed_pages=failed,
        pages_storage_provider="s3",
        pages_storage_uri=f"s3://test-bucket/{key}",
        pages_sha256=hashlib.sha256(payload).hexdigest(),
        pages_content_length=len(payload),
        started_at=instant,
        completed_at=instant,
    )


class MemoryArtifactStorage:
    def __init__(self, manifest: DownloadManifest, pdf: bytes) -> None:
        self.manifest = manifest
        self.pdf = pdf
        self.objects: dict[str, bytes] = {}
        self.content_types: dict[str, str] = {}
        self.sha256s: dict[str, str] = {}
        self.uploads: list[tuple[str, bool]] = []
        self.download_count = 0
        self.artifact_download_count = 0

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

    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        payload = self.objects.get(key)
        if payload is None:
            raise RuntimeError("missing artifact")
        self.artifact_download_count += 1
        destination.write_bytes(payload)
        stored = await self.get_artifact(key)
        assert stored is not None
        return stored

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

    def seed_artifact(
        self,
        key: str,
        payload: bytes,
        *,
        content_type: str = "application/x-ndjson; charset=utf-8",
    ) -> None:
        self.objects[key] = payload
        self.content_types[key] = content_type
        self.sha256s[key] = hashlib.sha256(payload).hexdigest()

    def _stored_pdf(self) -> StoredPdf:
        return StoredPdf(
            provider="s3",
            uri=self.manifest.storage_uri,
            size=len(self.pdf),
            crc32c=self.manifest.storage_crc32c,
            version_token=self.manifest.storage_version_token,
            etag=self.manifest.storage_etag,
        )
