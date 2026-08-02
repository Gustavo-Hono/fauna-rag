"""Persistência JSONL incremental e atômica."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from fauna_rag_scraper.models import DiscoveredDocument


class JsonLineModel(Protocol):
    def model_dump_json(self) -> str:
        """Serializa o modelo em uma única linha JSON."""
        ...


def write_models_atomic(path: Path, models: Iterable[JsonLineModel]) -> None:
    """Escreve no mesmo diretório, sincroniza e troca o destino atomicamente."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            for model in models:
                temporary.write(model.model_dump_json())
                temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def write_documents_atomic(path: Path, documents: Iterable[DiscoveredDocument]) -> None:
    """Mantém o nome público usado pelo estágio de descoberta."""

    write_models_atomic(path, documents)


def write_json_atomic(path: Path, payload: str) -> None:
    """Escreve um objeto JSON UTF-8 com as mesmas garantias dos snapshots JSONL."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
