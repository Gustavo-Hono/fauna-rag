"""Estado local incremental, reconciliação e snapshots da extração."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.downloading.io import InputDataError
from fauna_rag_scraper.extraction.models import (
    ExtractedPage,
    ExtractionCheckpoint,
    ExtractionManifest,
)
from fauna_rag_scraper.jsonl import write_json_atomic


class ExtractionStateError(RuntimeError):
    """O progresso local é corrompido ou incompatível com a execução."""


@dataclass(frozen=True, slots=True)
class PageProgress:
    count: int
    successful_pages: int
    empty_pages: int
    failed_pages: int


def append_page(path: Path, page: ExtractedPage) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(page.model_dump_json())
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())


def write_checkpoint(path: Path, checkpoint: ExtractionCheckpoint) -> None:
    write_json_atomic(path, checkpoint.model_dump_json())


def load_checkpoint(path: Path) -> ExtractionCheckpoint | None:
    try:
        payload = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ExtractionStateError("não foi possível ler o checkpoint") from error
    try:
        return ExtractionCheckpoint.model_validate_json(payload)
    except ValidationError as error:
        raise ExtractionStateError("checkpoint local é inválido") from error


def repair_partial_last_line(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as source:
        source.seek(-1, os.SEEK_END)
        if source.read(1) == b"\n":
            return False

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with path.open("rb") as source:
                for line in source:
                    if line.endswith(b"\n"):
                        temporary.write(line)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        return True
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def inspect_pages(
    path: Path,
    *,
    document_id: str,
    document_sha256: str,
    extraction_version: str,
    total_pages: int,
) -> PageProgress:
    if not path.exists():
        return PageProgress(0, 0, 0, 0)
    successful = empty = failed = count = 0
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    raise ExtractionStateError(f"linha vazia no pages.jsonl: {line_number}")
                try:
                    page = ExtractedPage.model_validate_json(line)
                except ValidationError as error:
                    raise ExtractionStateError(
                        f"página inválida no pages.jsonl: {line_number}"
                    ) from error
                if (
                    page.document_id != document_id
                    or page.document_sha256 != document_sha256
                    or page.extraction_version != extraction_version
                ):
                    raise ExtractionStateError("pages.jsonl pertence a outra extração")
                if page.pdf_page_index != count:
                    raise ExtractionStateError("pages.jsonl contém lacuna ou duplicata")
                count += 1
                successful += page.extraction_status == "ok"
                empty += page.extraction_status == "possible_scanned_page"
                failed += page.extraction_status == "failed"
    except UnicodeError as error:
        raise ExtractionStateError("pages.jsonl não contém UTF-8 válido") from error
    if count > total_pages:
        raise ExtractionStateError("pages.jsonl ultrapassa o total do PDF")
    return PageProgress(count, successful, empty, failed)


def reconcile_checkpoint(
    *,
    checkpoint: ExtractionCheckpoint | None,
    progress: PageProgress,
    document_id: str,
    document_sha256: str,
    extraction_version: str,
    total_pages: int,
    now: datetime,
) -> ExtractionCheckpoint:
    if checkpoint is not None:
        if (
            checkpoint.document_id != document_id
            or checkpoint.document_sha256 != document_sha256
            or checkpoint.extraction_version != extraction_version
            or checkpoint.total_pages != total_pages
        ):
            raise ExtractionStateError("checkpoint pertence a outro PDF ou versão")
        if checkpoint.next_page_index > progress.count:
            raise ExtractionStateError("checkpoint está à frente do pages.jsonl")
        started_at = checkpoint.started_at
    else:
        started_at = now

    status = "completed" if progress.count == total_pages else "in_progress"
    return ExtractionCheckpoint(
        status=status,
        document_id=document_id,
        document_sha256=document_sha256,
        extraction_version=extraction_version,
        total_pages=total_pages,
        next_page_index=progress.count,
        successful_pages=progress.successful_pages,
        empty_pages=progress.empty_pages,
        failed_pages=progress.failed_pages,
        started_at=started_at,
        updated_at=now,
    )


def read_extraction_manifests(
    path: Path,
    *,
    missing_ok: bool = False,
) -> list[ExtractionManifest]:
    try:
        source = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        if missing_ok:
            return []
        raise InputDataError(f"não foi possível ler {path}") from None
    except OSError as error:
        raise InputDataError(f"não foi possível ler {path}") from error

    manifests: list[ExtractionManifest] = []
    by_id: dict[str, ExtractionManifest] = {}
    with source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                manifest = ExtractionManifest.model_validate_json(line)
            except ValidationError as error:
                raise InputDataError(
                    f"manifesto de extração inválido na linha {line_number}"
                ) from error
            previous = by_id.get(manifest.document_id)
            if previous is not None and previous != manifest:
                raise InputDataError(f"manifesto conflitante na linha {line_number}")
            if previous is None:
                by_id[manifest.document_id] = manifest
                manifests.append(manifest)
    return manifests
