from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fauna_rag_scraper.chunking.models import TextChunk
from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.embeddings.models import EmbeddedChunk, EmbeddingManifest
from fauna_rag_scraper.indexing.builder import build_index
from fauna_rag_scraper.indexing.cache import IndexInputPaths
from fauna_rag_scraper.indexing.models import (
    IndexArtifact,
    KnowledgeIndexManifest,
    define_corpus,
)
from fauna_rag_scraper.storage.base import (
    StoredArtifact,
    StoredDownloadManifest,
    StoredPdf,
)


class MemoryArtifactStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.sha256s: dict[str, str] = {}
        self.content_types: dict[str, str] = {}
        self.download_count = 0

    def seed(
        self,
        key: str,
        payload: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> StoredArtifact:
        self.objects[key] = payload
        self.sha256s[key] = hashlib.sha256(payload).hexdigest()
        self.content_types[key] = content_type
        stored = self._stored(key)
        assert stored is not None
        return stored

    def _stored(self, key: str) -> StoredArtifact | None:
        payload = self.objects.get(key)
        if payload is None:
            return None
        return StoredArtifact(
            provider="s3",
            key=key,
            uri=f"s3://test-bucket/{key}",
            size=len(payload),
            sha256=self.sha256s[key],
            version_token="test-version",
            etag=f'"{len(payload)}"',
            content_type=self.content_types[key],
        )

    async def get_artifact(self, key: str) -> StoredArtifact | None:
        return self._stored(key)

    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        stored = self._stored(key)
        if stored is None:
            raise RuntimeError("artifact missing")
        self.download_count += 1
        destination.write_bytes(self.objects[key])
        return stored

    async def read_artifact(self, key: str, *, max_size_bytes: int) -> bytes | None:
        payload = self.objects.get(key)
        if payload is not None and len(payload) > max_size_bytes:
            raise RuntimeError("artifact too large")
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
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise RuntimeError("invalid upload hash")
        if key in self.objects and not overwrite and self.objects[key] != payload:
            raise RuntimeError("immutable collision")
        return self.seed(key, payload, content_type=content_type)

    async def get_download_manifest(self, document_id: str) -> StoredDownloadManifest | None:
        del document_id
        return None

    async def get_pdf(self, document_id: str, sha256: str) -> StoredPdf | None:
        del document_id, sha256
        return None

    def pdf_uri(self, document_id: str, sha256: str) -> str:
        return f"s3://test-bucket/raw/{document_id}/{sha256}.pdf"

    async def upload_pdf(self, **_kwargs: Any) -> StoredPdf:
        raise NotImplementedError

    async def upload_download_manifest(
        self,
        manifest: DownloadManifest,
        *,
        expected_latest_version_token: str | None = None,
    ) -> None:
        del manifest, expected_latest_version_token

    async def download_pdf(self, manifest: DownloadManifest, destination: Path) -> StoredPdf:
        del manifest, destination
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class PublishedIndex:
    manifest: KnowledgeIndexManifest
    chunks: tuple[TextChunk, ...]
    keys: tuple[str, str, str, str, str]


def publish_test_index(
    tmp_path: Path,
    storage: MemoryArtifactStorage,
    *,
    documents: tuple[tuple[str, tuple[str, ...], tuple[tuple[float, ...], ...]], ...] | None = None,
    prefix: str = "indexes/knowledge",
) -> PublishedIndex:
    definitions = documents or (
        (
            "fonte-aaaaaaaaaaaaaaaa",
            ("ameaças à onça-pintada", "habitat do lobo-guará", "conservação da fauna"),
            ((3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (2.0, 2.0, 0.0)),
        ),
    )
    manifests: list[EmbeddingManifest] = []
    inputs: dict[str, IndexInputPaths] = {}
    all_chunks: dict[str, list[TextChunk]] = {}
    instant = datetime(2026, 8, 12, 12, tzinfo=UTC)
    for document_id, texts, vectors in definitions:
        if len(texts) != len(vectors):
            raise ValueError("texts e vectors divergentes")
        document_sha256 = hashlib.sha256(f"%PDF-{document_id}".encode()).hexdigest()
        chunks = [
            _chunk(document_id, document_sha256, index, text) for index, text in enumerate(texts)
        ]
        embedded = [
            EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                document_id=chunk.document_id,
                document_sha256=chunk.document_sha256,
                text_sha256=chunk.text_sha256,
                embedding=vector,
                embedding_dimensions=len(vector),
                embedding_model="text-multilingual-embedding-002",
                token_count=chunk.estimated_token_count,
                extraction_version=chunk.extraction_version,
                chunking_version=chunk.chunking_version,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        chunks_payload = _jsonl(chunks)
        embeddings_payload = _jsonl(embedded)
        chunks_key = f"source/{document_id}/chunks.jsonl"
        embeddings_key = f"source/{document_id}/embeddings.jsonl"
        chunks_path = tmp_path / "inputs" / document_id / "chunks.jsonl"
        embeddings_path = tmp_path / "inputs" / document_id / "embeddings.jsonl"
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        chunks_path.write_bytes(chunks_payload)
        embeddings_path.write_bytes(embeddings_payload)
        manifest = EmbeddingManifest(
            source_id="fonte",
            document_id=document_id,
            document_sha256=document_sha256,
            title=f"Documento {document_id}",
            source_url=f"https://example.test/{document_id}.pdf",
            extraction_version="v1",
            chunking_version="v1",
            chunking_status="completed",
            chunks_storage_provider="s3",
            chunks_storage_uri=f"s3://test-bucket/{chunks_key}",
            chunks_sha256=hashlib.sha256(chunks_payload).hexdigest(),
            chunks_content_length=len(chunks_payload),
            chunk_count=len(chunks),
            embedding_model="text-multilingual-embedding-002",
            embedding_dimensions=3,
            batch_size=min(5, len(chunks)),
            embedded_chunks=len(chunks),
            request_count=1,
            input_token_count=sum(item.token_count for item in embedded),
            input_character_count=sum(len(item.text) for item in chunks),
            embeddings_storage_provider="s3",
            embeddings_storage_uri=f"s3://test-bucket/{embeddings_key}",
            embeddings_sha256=hashlib.sha256(embeddings_payload).hexdigest(),
            embeddings_content_length=len(embeddings_payload),
            started_at=instant,
            completed_at=instant,
        )
        manifests.append(manifest)
        inputs[document_id] = IndexInputPaths(chunks_path, embeddings_path, 0)
        all_chunks[document_id] = chunks

    ordered, index_documents, corpus_sha256, corpus_version = define_corpus(manifests)
    built = build_index(
        documents=tuple((item, inputs[item.document_id]) for item in ordered),
        output_directory=tmp_path / "build",
        dimensions=3,
        batch_size=2,
    )
    version_prefix = f"{prefix}/versions/{corpus_version}/knowledge-v1"
    keys = (
        f"{version_prefix}/knowledge.index",
        f"{version_prefix}/chunks.jsonl",
        f"{version_prefix}/vector-map.jsonl",
        f"{version_prefix}/manifest.json",
        f"{prefix}/latest.json",
    )
    stored_index = storage.seed(keys[0], built.index.path.read_bytes())
    stored_chunks = storage.seed(
        keys[1],
        built.chunks.path.read_bytes(),
        content_type="application/x-ndjson; charset=utf-8",
    )
    stored_map = storage.seed(
        keys[2],
        built.vector_map.path.read_bytes(),
        content_type="application/x-ndjson; charset=utf-8",
    )
    manifest = KnowledgeIndexManifest(
        corpus_version=corpus_version,
        corpus_sha256=corpus_sha256,
        embedding_provider=ordered[0].embedding_provider,
        embedding_model=ordered[0].embedding_model,
        embedding_dimensions=ordered[0].embedding_dimensions,
        embedding_task_type=ordered[0].embedding_task_type,
        embedding_version=ordered[0].embedding_version,
        chunking_version=ordered[0].chunking_version,
        document_count=len(index_documents),
        chunk_count=built.chunk_count,
        documents=index_documents,
        index_artifact=_artifact(stored_index),
        chunks_artifact=_artifact(stored_chunks),
        vector_map_artifact=_artifact(stored_map),
        created_at=instant,
    )
    manifest_payload = (manifest.model_dump_json() + "\n").encode()
    storage.seed(keys[3], manifest_payload, content_type="application/json")
    storage.seed(keys[4], manifest_payload, content_type="application/json")
    ordered_chunks = tuple(chunk for item in ordered for chunk in all_chunks[item.document_id])
    return PublishedIndex(manifest, ordered_chunks, keys)


def replace_manifest_artifact(
    storage: MemoryArtifactStorage,
    published: PublishedIndex,
    *,
    kind: str,
    payload: bytes,
) -> KnowledgeIndexManifest:
    positions = {"index": 0, "chunks": 1, "map": 2}
    fields = {"index": "index_artifact", "chunks": "chunks_artifact", "map": "vector_map_artifact"}
    key = published.keys[positions[kind]]
    stored = storage.seed(key, payload)
    artifact = _artifact(stored)
    manifest = published.manifest.model_copy(update={fields[kind]: artifact})
    serialized = (manifest.model_dump_json() + "\n").encode()
    storage.seed(published.keys[3], serialized, content_type="application/json")
    storage.seed(published.keys[4], serialized, content_type="application/json")
    return manifest


def _chunk(document_id: str, document_sha256: str, index: int, text: str) -> TextChunk:
    return TextChunk(
        chunk_id=f"{document_id}-{document_sha256[:12]}-p{index + 1:04d}-c000",
        chunk_index=index,
        page_chunk_index=0,
        document_id=document_id,
        document_sha256=document_sha256,
        title=f"Documento {document_id}",
        pdf_page_index_start=index,
        pdf_page_index_end=index,
        page_start=index + 1,
        page_end=index + 1,
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        character_count=len(text),
        estimated_token_count=max(1, len(text.split())),
        source_url=f"https://example.test/{document_id}.pdf",
        common_names=("onça-pintada",) if "onça" in text else (),
        scientific_names=("Panthera onca",) if "onça" in text else (),
        extraction_version="v1",
        chunking_version="v1",
    )


def _jsonl(models: list[Any]) -> bytes:
    return "".join(f"{item.model_dump_json()}\n" for item in models).encode()


def _artifact(stored: StoredArtifact) -> IndexArtifact:
    assert stored.sha256 is not None
    return IndexArtifact(
        storage_provider=stored.provider,
        storage_uri=stored.uri,
        sha256=stored.sha256,
        content_length=stored.size,
    )
