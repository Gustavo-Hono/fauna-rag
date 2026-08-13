"""Leitura e escrita do snapshot local do índice de conhecimento."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.downloading.io import InputDataError
from fauna_rag_scraper.indexing.models import KnowledgeIndexManifest
from fauna_rag_scraper.jsonl import write_json_atomic


def read_knowledge_index_manifest(
    path: Path,
    *,
    missing_ok: bool = False,
) -> KnowledgeIndexManifest | None:
    try:
        payload = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if missing_ok:
            return None
        raise InputDataError(f"não foi possível ler {path}") from None
    except (OSError, UnicodeError) as error:
        raise InputDataError(f"não foi possível ler {path}") from error
    try:
        return KnowledgeIndexManifest.model_validate_json(payload)
    except ValidationError as error:
        raise InputDataError("snapshot do índice é inválido") from error


def write_knowledge_index_manifest(path: Path, manifest: KnowledgeIndexManifest) -> None:
    write_json_atomic(path, manifest.model_dump_json())
