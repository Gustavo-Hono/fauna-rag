"""Interface de linha de comando do pipeline de ingestão."""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.config import ConfigurationError, ScraperSettings, load_sources
from fauna_rag_scraper.discovery.clients import PatchrightBrowserFetcher, ScraplingStaticFetcher
from fauna_rag_scraper.discovery.service import DiscoveryService
from fauna_rag_scraper.downloading.client import PdfDownloader
from fauna_rag_scraper.downloading.io import (
    InputDataError,
    read_discovered_documents,
    read_download_manifests,
)
from fauna_rag_scraper.downloading.models import DownloadManifest
from fauna_rag_scraper.downloading.service import DownloadService
from fauna_rag_scraper.jsonl import write_documents_atomic, write_models_atomic
from fauna_rag_scraper.logging import configure_logging, log_event
from fauna_rag_scraper.models import DiscoveredDocument
from fauna_rag_scraper.storage.factory import create_artifact_storage


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fauna-rag-scraper",
        description="Pipeline de ingestão do FaunaRAG Brasil",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    discover = subparsers.add_parser("discover", help="descobre PDFs nas fontes cadastradas")
    discover.add_argument(
        "--config",
        type=Path,
        default=Path("config/sources.yaml"),
        help="arquivo YAML de fontes permitidas",
    )
    discover.add_argument(
        "--source",
        help="id de uma fonte cadastrada; por padrão processa todas",
    )
    discover.add_argument(
        "--output",
        type=Path,
        default=Path("data/discoveries/documents-discovered.jsonl"),
        help="snapshot JSONL de saída",
    )

    download = subparsers.add_parser(
        "download",
        help="baixa os PDFs descobertos e publica artefatos no storage configurado",
    )
    download.add_argument(
        "--config",
        type=Path,
        default=Path("config/sources.yaml"),
        help="arquivo YAML usado para revalidar source_id e allowlist",
    )
    download.add_argument(
        "--input",
        type=Path,
        default=Path("data/discoveries/documents-discovered.jsonl"),
        help="snapshot JSONL produzido por discover",
    )
    download.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/documents-downloaded.jsonl"),
        help="snapshot local dos manifestos publicados",
    )
    download.add_argument(
        "--document-id",
        dest="document_ids",
        action="append",
        help="limita a execução a um document_id; pode ser repetido",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = configure_logging("INFO")

    try:
        settings = ScraperSettings()
        logger = configure_logging(settings.log_level)
        if args.command == "discover":
            return _run_discovery(args, settings, logger)
        if args.command == "download":
            return _run_download(args, settings, logger)
        raise ConfigurationError(f"comando desconhecido: {args.command}")
    except KeyboardInterrupt:
        log_event(logger, logging.WARNING, "run_interrupted")
        return 130
    except (ConfigurationError, InputDataError, ValidationError) as error:
        log_event(
            logger,
            logging.ERROR,
            "configuration_error",
            error_type=type(error).__name__,
        )
        return 1
    except OSError as error:
        log_event(
            logger,
            logging.ERROR,
            "filesystem_error",
            error_type=type(error).__name__,
        )
        return 1
    except Exception as error:
        log_event(
            logger,
            logging.ERROR,
            "runtime_error",
            error_type=type(error).__name__,
        )
        return 1


def _run_discovery(
    args: argparse.Namespace,
    settings: ScraperSettings,
    logger: logging.Logger,
) -> int:
    sources = load_sources(args.config, args.source)
    result = asyncio.run(
        DiscoveryService(
            settings=settings,
            static_fetcher=ScraplingStaticFetcher(),
            browser_fetcher=PatchrightBrowserFetcher(),
            logger=logger,
        ).discover(sources)
    )
    if result.processed_pages == 0 or result.failed_pages > 0 or result.incomplete_sources:
        log_event(
            logger,
            logging.ERROR,
            "discovery_run_failed",
            processed_pages=result.processed_pages,
            failed_pages=result.failed_pages,
            incomplete_sources=",".join(result.incomplete_sources),
        )
        return 1

    write_documents_atomic(args.output, result.documents)
    log_event(
        logger,
        logging.INFO,
        "discovery_run_completed",
        document_count=len(result.documents),
        processed_pages=result.processed_pages,
        browser_fallbacks=result.browser_fallbacks,
        output=str(args.output),
    )
    return 0


def _run_download(
    args: argparse.Namespace,
    settings: ScraperSettings,
    logger: logging.Logger,
) -> int:
    sources = load_sources(args.config)
    documents = read_discovered_documents(args.input)
    documents = _filter_documents(documents, args.document_ids)
    if not documents:
        raise InputDataError("nenhum documento selecionado para download")
    previous_snapshot = (
        read_download_manifests(args.output, missing_ok=True) if args.document_ids else []
    )

    storage = create_artifact_storage(settings)
    downloader = PdfDownloader(
        temporary_directory=settings.download_temp_directory,
        max_size_bytes=settings.pdf_max_size_bytes,
        chunk_size_bytes=settings.pdf_download_chunk_size_bytes,
        timeout_seconds=settings.timeout_seconds,
        max_attempts=settings.max_attempts,
    )
    result = asyncio.run(
        DownloadService(
            settings=settings,
            downloader=downloader,
            storage=storage,
            sources=sources,
            logger=logger,
        ).run(documents)
    )
    if result.failed_count > 0 or len(result.manifests) != len(documents):
        log_event(
            logger,
            logging.ERROR,
            "download_run_failed",
            attempted_count=result.attempted_count,
            downloaded_count=result.downloaded_count,
            unchanged_count=result.unchanged_count,
            failed_count=result.failed_count,
        )
        return 1

    manifests = (
        _merge_manifests(previous_snapshot, result.manifests)
        if args.document_ids
        else result.manifests
    )
    write_models_atomic(args.output, manifests)
    log_event(
        logger,
        logging.INFO,
        "download_run_completed",
        attempted_count=result.attempted_count,
        downloaded_count=result.downloaded_count,
        unchanged_count=result.unchanged_count,
        manifest_count=len(manifests),
        output=str(args.output),
    )
    return 0


def _filter_documents(
    documents: list[DiscoveredDocument],
    selected_ids: list[str] | None,
) -> list[DiscoveredDocument]:
    if not selected_ids:
        return documents

    selected = set(selected_ids)
    available = {document.document_id for document in documents}
    missing = sorted(selected - available)
    if missing:
        raise InputDataError(f"document_id não encontrado: {', '.join(missing)}")
    return [document for document in documents if document.document_id in selected]


def _merge_manifests(
    previous: list[DownloadManifest],
    current: tuple[DownloadManifest, ...],
) -> tuple[DownloadManifest, ...]:
    by_id = {manifest.document_id: manifest for manifest in previous}
    by_id.update({manifest.document_id: manifest for manifest in current})
    return tuple(by_id[document_id] for document_id in sorted(by_id))


def run() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    run()
