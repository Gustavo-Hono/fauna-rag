"""Contrato de armazenamento para download e testes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from fauna_rag_scraper.downloading.models import DownloadManifest


@dataclass(frozen=True, slots=True)
class StoredPdf:
    """Metadados hidratados de um PDF no armazenamento."""

    provider: Literal["s3", "gcs"]
    uri: str
    size: int
    crc32c: str
    version_token: str
    etag: str | None


@dataclass(frozen=True, slots=True)
class StoredDownloadManifest:
    manifest: DownloadManifest
    version_token: str


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    """Metadados neutros de um objeto persistido pelo pipeline."""

    provider: Literal["s3", "gcs"]
    key: str
    uri: str
    size: int
    sha256: str | None
    version_token: str
    etag: str | None
    content_type: str


class ArtifactStorage(Protocol):
    async def get_download_manifest(self, document_id: str) -> StoredDownloadManifest | None:
        """Obtém o manifesto mais recente do documento."""
        ...

    async def get_pdf(self, document_id: str, sha256: str) -> StoredPdf | None:
        """Obtém metadados do PDF, ou None quando ele não existe."""
        ...

    def pdf_uri(self, document_id: str, sha256: str) -> str:
        """Retorna a URI determinística do PDF."""
        ...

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
        """Cria um PDF imutável e valida colisões concorrentes."""
        ...

    async def upload_download_manifest(
        self,
        manifest: DownloadManifest,
        *,
        expected_latest_version_token: str | None = None,
    ) -> None:
        """Persiste uma versão imutável e atualiza o ponteiro latest."""
        ...


class ExtractionArtifactStorage(ArtifactStorage, Protocol):
    """Extensão genérica exigida pelos estágios posteriores ao download."""

    async def download_pdf(self, manifest: DownloadManifest, destination: Path) -> StoredPdf:
        """Materializa exatamente a versão de PDF descrita pelo manifesto."""
        ...

    async def get_artifact(self, key: str) -> StoredArtifact | None:
        """Obtém metadados neutros de uma chave relativa do bucket."""
        ...

    async def download_artifact(self, key: str, destination: Path) -> StoredArtifact:
        """Materializa um artefato genérico em arquivo local."""
        ...

    async def read_artifact(self, key: str, *, max_size_bytes: int) -> bytes | None:
        """Lê integralmente um artefato pequeno, aplicando limite de tamanho."""
        ...

    async def upload_artifact(
        self,
        *,
        key: str,
        path: Path,
        content_type: str,
        sha256: str,
        overwrite: bool = False,
    ) -> StoredArtifact:
        """Publica arquivo genérico, imutável por padrão, e valida convergência."""
        ...
