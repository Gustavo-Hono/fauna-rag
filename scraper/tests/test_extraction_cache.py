from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.extraction.cache import ExtractionCache, PdfCacheError, validate_pdf
from fauna_rag_scraper.logging import configure_logging
from fauna_rag_scraper.storage.base import StoredPdf
from pdf_fixtures import MemoryArtifactStorage, create_pdf, download_manifest


class InterruptedDownloadStorage(MemoryArtifactStorage):
    async def download_pdf(
        self,
        manifest: DownloadManifest,
        destination: Path,
    ) -> StoredPdf:
        del manifest
        destination.write_bytes(self.pdf[:20])
        raise OSError("download interrompido")


class WrongVersionStorage(MemoryArtifactStorage):
    async def download_pdf(
        self,
        manifest: DownloadManifest,
        destination: Path,
    ) -> StoredPdf:
        del manifest
        destination.write_bytes(self.pdf)
        return replace(self._stored_pdf(), version_token="another-version")


def test_downloads_to_validated_cache_and_reuses_it(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    payload = create_pdf(source, ["texto"])
    manifest = download_manifest(payload)
    storage = MemoryArtifactStorage(manifest, payload)
    cache = ExtractionCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    first, first_hit = asyncio.run(cache.materialize(manifest))
    second, second_hit = asyncio.run(cache.materialize(manifest))

    assert first == second
    assert first.read_bytes() == payload
    assert not first_hit
    assert second_hit
    assert storage.download_count == 1
    assert list(first.parent.glob("*.part.*")) == []


def test_invalid_cache_is_not_trusted_by_filename(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    payload = create_pdf(source, ["correto"])
    manifest = download_manifest(payload)
    storage = MemoryArtifactStorage(manifest, payload)
    cache = ExtractionCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )
    destination = cache.pdf_path(manifest)
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"%PDF-corrompido")

    materialized, cache_hit = asyncio.run(cache.materialize(manifest))

    assert not cache_hit
    assert materialized.read_bytes() == payload
    assert storage.download_count == 1


def test_validate_pdf_rejects_incomplete_file(tmp_path: Path) -> None:
    path = tmp_path / "incomplete.pdf"
    payload = create_pdf(tmp_path / "valid.pdf", ["válido"])
    manifest = download_manifest(payload)
    path.write_bytes(payload[:20])

    with pytest.raises(PdfCacheError):
        validate_pdf(path, manifest)


def test_interrupted_download_removes_partial_file(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "source.pdf", ["válido"])
    manifest = download_manifest(payload)
    storage = InterruptedDownloadStorage(manifest, payload)
    cache = ExtractionCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    with pytest.raises(OSError, match="interrompido"):
        asyncio.run(cache.materialize(manifest))

    destination = cache.pdf_path(manifest)
    assert not destination.exists()
    assert list(destination.parent.glob("*.part.*")) == []


def test_downloaded_pdf_must_match_manifest_version_identity(tmp_path: Path) -> None:
    payload = create_pdf(tmp_path / "source.pdf", ["válido"])
    manifest = download_manifest(payload)
    storage = WrongVersionStorage(manifest, payload)
    cache = ExtractionCache(
        root=tmp_path / "cache",
        storage=storage,
        logger=configure_logging("CRITICAL"),
    )

    with pytest.raises(PdfCacheError, match="diverge"):
        asyncio.run(cache.materialize(manifest))

    destination = cache.pdf_path(manifest)
    assert not destination.exists()
    assert list(destination.parent.glob("*.part.*")) == []
