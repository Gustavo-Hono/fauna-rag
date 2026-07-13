"""Leitura validada dos artefatos JSONL do pipeline."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.downloading.models import DownloadManifest, parse_download_manifest
from fauna_rag_scraper.identity import document_id_for
from fauna_rag_scraper.models import DiscoveredDocument


class InputDataError(ValueError):
    """JSONL de entrada ausente, inválido ou inconsistente."""


def read_discovered_documents(path: Path) -> list[DiscoveredDocument]:
    """Lê o snapshot de descoberta sem materializar PDFs ou HTML."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise InputDataError(f"não foi possível ler {path}") from error

    documents: list[DiscoveredDocument] = []
    by_id: dict[str, DiscoveredDocument] = {}
    by_url: dict[str, str] = {}

    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            document = DiscoveredDocument.model_validate_json(line)
        except ValidationError as error:
            raise InputDataError(f"JSONL inválido na linha {line_number}") from error

        expected_id = document_id_for(document.source_id, document.pdf_url)
        if document.document_id != expected_id:
            raise InputDataError(f"document_id não corresponde à URL na linha {line_number}")

        previous = by_id.get(document.document_id)
        if previous is not None:
            if previous == document:
                continue
            raise InputDataError(f"document_id conflitante na linha {line_number}")

        previous_id = by_url.get(document.pdf_url)
        if previous_id is not None and previous_id != document.document_id:
            raise InputDataError(f"pdf_url duplicada na linha {line_number}")

        by_id[document.document_id] = document
        by_url[document.pdf_url] = document.document_id
        documents.append(document)

    return documents


def read_download_manifests(
    path: Path,
    *,
    missing_ok: bool = False,
) -> list[DownloadManifest]:
    """Read and validate a local download-manifest snapshot."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        if missing_ok:
            return []
        raise InputDataError(f"não foi possível ler {path}") from None
    except OSError as error:
        raise InputDataError(f"não foi possível ler {path}") from error

    manifests: list[DownloadManifest] = []
    by_id: dict[str, DownloadManifest] = {}
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            manifest = parse_download_manifest(line)
        except (TypeError, ValueError) as error:
            raise InputDataError(f"manifesto JSONL inválido na linha {line_number}") from error

        previous = by_id.get(manifest.document_id)
        if previous is not None:
            if previous == manifest:
                continue
            raise InputDataError(f"manifesto conflitante na linha {line_number}")
        by_id[manifest.document_id] = manifest
        manifests.append(manifest)

    return manifests
