from __future__ import annotations

import base64
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import google_crc32c
import pymupdf

from fauna_rag_scraper.chunking.models import ChunkingManifest, TextChunk
from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.embeddings.models import EmbeddedChunk, EmbeddingManifest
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


def text_chunks_payload(chunks: list[TextChunk]) -> bytes:
    return ("".join(f"{chunk.model_dump_json()}\n" for chunk in chunks)).encode("utf-8")


def embedded_chunks_payload(chunks: list[EmbeddedChunk]) -> bytes:
    return ("".join(f"{chunk.model_dump_json()}\n" for chunk in chunks)).encode("utf-8")


def text_chunk(
    document_sha256: str,
    index: int,
    text: str,
    *,
    document_id: str = DOCUMENT_ID,
) -> TextChunk:
    return TextChunk(
        chunk_id=f"{document_id}-{document_sha256[:12]}-p{index + 1:04d}-c000",
        chunk_index=index,
        page_chunk_index=0,
        document_id=document_id,
        document_sha256=document_sha256,
        title="Documento de teste",
        pdf_page_index_start=index,
        pdf_page_index_end=index,
        page_start=index + 1,
        page_end=index + 1,
        text=text,
        text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        character_count=len(text),
        estimated_token_count=len(text.split()),
        source_url="https://www.gov.br/icmbio/documento.pdf",
        extraction_version="v1",
        chunking_version="v1",
    )


def embedded_chunk(
    chunk: TextChunk,
    vector: tuple[float, ...],
    *,
    model: str = "text-multilingual-embedding-002",
) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        document_id=chunk.document_id,
        document_sha256=chunk.document_sha256,
        text_sha256=chunk.text_sha256,
        embedding=vector,
        embedding_dimensions=len(vector),
        embedding_model=model,
        token_count=chunk.estimated_token_count,
        extraction_version=chunk.extraction_version,
        chunking_version=chunk.chunking_version,
    )


def embedding_manifest(
    chunking: ChunkingManifest,
    embeddings: list[EmbeddedChunk],
    *,
    embeddings_key: str | None = None,
) -> EmbeddingManifest:
    payload = embedded_chunks_payload(embeddings)
    key = embeddings_key or (
        f"processed/embeddings/{chunking.document_id}/{chunking.document_sha256}/"
        f"{chunking.extraction_version}/{chunking.chunking_version}/v1/"
        f"{embeddings[0].embedding_model}/embeddings.jsonl"
    )
    instant = datetime(2026, 8, 1, 15, tzinfo=UTC)
    return EmbeddingManifest(
        source_id=chunking.source_id,
        document_id=chunking.document_id,
        document_sha256=chunking.document_sha256,
        title=chunking.title,
        source_url=chunking.source_url,
        extraction_version=chunking.extraction_version,
        chunking_version=chunking.chunking_version,
        chunking_status=chunking.status,
        chunks_storage_provider=chunking.chunks_storage_provider,
        chunks_storage_uri=chunking.chunks_storage_uri,
        chunks_sha256=chunking.chunks_sha256,
        chunks_content_length=chunking.chunks_content_length,
        chunk_count=chunking.chunk_count,
        embedding_model=embeddings[0].embedding_model,
        embedding_dimensions=embeddings[0].embedding_dimensions,
        batch_size=min(5, len(embeddings)),
        embedded_chunks=len(embeddings),
        request_count=1,
        input_token_count=sum(item.token_count for item in embeddings),
        input_character_count=1,
        embeddings_storage_provider="s3",
        embeddings_storage_uri=f"s3://test-bucket/{key}",
        embeddings_sha256=hashlib.sha256(payload).hexdigest(),
        embeddings_content_length=len(payload),
        started_at=instant,
        completed_at=instant,
    )


def chunking_manifest(
    extraction: ExtractionManifest,
    chunks: list[TextChunk],
    *,
    chunks_key: str | None = None,
) -> ChunkingManifest:
    payload = text_chunks_payload(chunks)
    key = chunks_key or (
        f"processed/chunks/{extraction.document_id}/{extraction.document_sha256}/v1/v1/chunks.jsonl"
    )
    instant = datetime(2026, 8, 1, 14, tzinfo=UTC)
    return ChunkingManifest(
        source_id=extraction.source_id,
        document_id=extraction.document_id,
        document_sha256=extraction.document_sha256,
        title=extraction.title,
        source_url=extraction.pdf_url,
        extraction_version=extraction.extraction_version,
        extraction_status=extraction.status,
        pages_storage_provider=extraction.pages_storage_provider,
        pages_storage_uri=extraction.pages_storage_uri,
        pages_sha256=extraction.pages_sha256,
        pages_content_length=extraction.pages_content_length,
        chunking_version="v1",
        target_tokens=800,
        max_tokens=900,
        overlap_tokens=120,
        status="completed",
        total_pages=extraction.total_pages,
        chunked_pages=extraction.total_pages,
        skipped_pages=0,
        chunk_count=len(chunks),
        chunks_storage_provider="s3",
        chunks_storage_uri=f"s3://test-bucket/{key}",
        chunks_sha256=hashlib.sha256(payload).hexdigest(),
        chunks_content_length=len(payload),
        started_at=instant,
        completed_at=instant,
    )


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


def indexing_input(
    *,
    document_id: str = DOCUMENT_ID,
    texts: tuple[str, ...] = ("Panthera onca",),
    vectors: tuple[tuple[float, ...], ...] = ((1.0, 0.0, 0.0),),
) -> tuple[
    DownloadManifest, ChunkingManifest, EmbeddingManifest, list[TextChunk], list[EmbeddedChunk]
]:
    if len(texts) != len(vectors):
        raise ValueError("texts e vectors devem ter o mesmo tamanho")
    payload = f"%PDF-{document_id}".encode()
    sha256 = hashlib.sha256(payload).hexdigest()
    download = download_manifest(
        payload,
        document_id=document_id,
        storage_uri=f"s3://test-bucket/raw/pdfs/{document_id}/{sha256}.pdf",
    )
    pages = [
        ExtractedPage(
            document_id=document_id,
            document_sha256=download.sha256,
            pdf_page_index=index,
            page_number=index + 1,
            text=text,
            character_count=len(text),
            extraction_status="ok",
        )
        for index, text in enumerate(texts)
    ]
    extraction = extraction_manifest(download, pages)
    chunks = [
        text_chunk(download.sha256, index, text, document_id=document_id)
        for index, text in enumerate(texts)
    ]
    chunking = chunking_manifest(extraction, chunks)
    embedded = [
        embedded_chunk(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    embedding = embedding_manifest(chunking, embedded)
    return download, chunking, embedding, chunks, embedded
