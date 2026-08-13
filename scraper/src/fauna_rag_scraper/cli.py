"""Interface de linha de comando do pipeline de ingestão."""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from fauna_rag_scraper.chunking.io import read_chunking_manifests
from fauna_rag_scraper.chunking.models import ChunkingManifest
from fauna_rag_scraper.chunking.service import ChunkingService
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
from fauna_rag_scraper.embeddings.io import read_embedding_manifests
from fauna_rag_scraper.embeddings.models import EmbeddingManifest
from fauna_rag_scraper.embeddings.service import EmbeddingService
from fauna_rag_scraper.extraction.io import read_extraction_manifests
from fauna_rag_scraper.extraction.models import ExtractionManifest
from fauna_rag_scraper.extraction.service import ExtractionService
from fauna_rag_scraper.indexing.io import write_knowledge_index_manifest
from fauna_rag_scraper.indexing.service import KnowledgeIndexService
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

    extract = subparsers.add_parser(
        "extract",
        help="extrai incrementalmente as páginas dos PDFs armazenados",
    )
    extract.add_argument(
        "--input",
        type=Path,
        default=Path("data/manifests/documents-downloaded.jsonl"),
        help="snapshot JSONL produzido por download",
    )
    extract.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/documents-extracted.jsonl"),
        help="snapshot local dos manifestos de extração",
    )
    extract.add_argument(
        "--document-id",
        dest="document_ids",
        action="append",
        help="limita a execução a um document_id; pode ser repetido",
    )
    extract.add_argument(
        "--force",
        action="store_true",
        help="remove somente o progresso local e reextrai desde a primeira página",
    )

    chunk = subparsers.add_parser(
        "chunk",
        help="divide páginas extraídas em chunks determinísticos e citáveis",
    )
    chunk.add_argument(
        "--input",
        type=Path,
        default=Path("data/manifests/documents-extracted.jsonl"),
        help="snapshot JSONL produzido por extract",
    )
    chunk.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/documents-chunked.jsonl"),
        help="snapshot local dos manifestos de chunking",
    )
    chunk.add_argument(
        "--document-id",
        dest="document_ids",
        action="append",
        help="limita a execução a um document_id; pode ser repetido",
    )
    chunk.add_argument(
        "--force",
        action="store_true",
        help="remove somente o progresso local e recria os chunks desde a primeira página",
    )

    embed = subparsers.add_parser(
        "embed",
        help="gera embeddings incrementais dos chunks usando Vertex AI",
    )
    embed.add_argument(
        "--input",
        type=Path,
        default=Path("data/manifests/documents-chunked.jsonl"),
        help="snapshot JSONL produzido por chunk",
    )
    embed.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/documents-embedded.jsonl"),
        help="snapshot local dos manifestos de embeddings",
    )
    embed.add_argument(
        "--document-id",
        dest="document_ids",
        action="append",
        help="limita a execução a um document_id; pode ser repetido",
    )
    embed.add_argument(
        "--force",
        action="store_true",
        help="remove somente o progresso local e gera os embeddings novamente",
    )

    index = subparsers.add_parser(
        "index",
        help="constrói e publica o índice FAISS versionado do corpus",
    )
    index.add_argument(
        "--input",
        type=Path,
        default=Path("data/manifests/documents-embedded.jsonl"),
        help="snapshot JSONL produzido por embed",
    )
    index.add_argument(
        "--output",
        type=Path,
        default=Path("data/manifests/knowledge-index.json"),
        help="snapshot JSON do manifesto do índice",
    )
    index.add_argument(
        "--document-id",
        dest="document_ids",
        action="append",
        help="limita o corpus a um document_id; pode ser repetido",
    )
    index.add_argument(
        "--force",
        action="store_true",
        help="remove somente o build local e reconstrói o mesmo índice versionado",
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
        if args.command == "extract":
            return _run_extraction(args, settings, logger)
        if args.command == "chunk":
            return _run_chunking(args, settings, logger)
        if args.command == "embed":
            return _run_embedding(args, settings, logger)
        if args.command == "index":
            return _run_indexing(args, settings, logger)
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


def _run_extraction(
    args: argparse.Namespace,
    settings: ScraperSettings,
    logger: logging.Logger,
) -> int:
    downloads = read_download_manifests(args.input)
    downloads = _filter_download_manifests(downloads, args.document_ids)
    if not downloads:
        raise InputDataError("nenhum documento selecionado para extração")
    previous_snapshot = (
        read_extraction_manifests(args.output, missing_ok=True) if args.document_ids else []
    )
    storage = create_artifact_storage(settings)
    result = asyncio.run(
        ExtractionService(
            settings=settings,
            storage=storage,
            logger=logger,
        ).run(downloads, force=bool(args.force))
    )
    if result.failed_count > 0 or len(result.manifests) != len(downloads):
        log_event(
            logger,
            logging.ERROR,
            "extraction_run_failed",
            attempted_count=result.attempted_count,
            extracted_count=result.extracted_count,
            resumed_count=result.resumed_count,
            unchanged_count=result.unchanged_count,
            failed_count=result.failed_count,
        )
        return 1

    manifests = (
        _merge_extraction_manifests(previous_snapshot, result.manifests)
        if args.document_ids
        else result.manifests
    )
    write_models_atomic(args.output, manifests)
    log_event(
        logger,
        logging.INFO,
        "extraction_run_completed",
        attempted_count=result.attempted_count,
        extracted_count=result.extracted_count,
        resumed_count=result.resumed_count,
        unchanged_count=result.unchanged_count,
        successful_pages=result.successful_pages,
        empty_pages=result.empty_pages,
        failed_pages=result.failed_pages,
        resumed_pages=result.resumed_pages,
        manifest_count=len(manifests),
        output=str(args.output),
    )
    return 0


def _run_chunking(
    args: argparse.Namespace,
    settings: ScraperSettings,
    logger: logging.Logger,
) -> int:
    extractions = read_extraction_manifests(args.input)
    extractions = _filter_extraction_manifests(extractions, args.document_ids)
    if not extractions:
        raise InputDataError("nenhum documento selecionado para chunking")
    previous_snapshot = (
        read_chunking_manifests(args.output, missing_ok=True) if args.document_ids else []
    )
    storage = create_artifact_storage(settings)
    result = asyncio.run(
        ChunkingService(
            settings=settings,
            storage=storage,
            logger=logger,
        ).run(extractions, force=bool(args.force))
    )
    if result.failed_count > 0 or len(result.manifests) != len(extractions):
        log_event(
            logger,
            logging.ERROR,
            "chunking_run_failed",
            attempted_count=result.attempted_count,
            chunked_count=result.chunked_count,
            resumed_count=result.resumed_count,
            unchanged_count=result.unchanged_count,
            failed_count=result.failed_count,
        )
        return 1

    manifests = (
        _merge_chunking_manifests(previous_snapshot, result.manifests)
        if args.document_ids
        else result.manifests
    )
    write_models_atomic(args.output, manifests)
    log_event(
        logger,
        logging.INFO,
        "chunking_run_completed",
        attempted_count=result.attempted_count,
        chunked_count=result.chunked_count,
        resumed_count=result.resumed_count,
        unchanged_count=result.unchanged_count,
        chunk_count=result.chunk_count,
        chunked_pages=result.chunked_pages,
        skipped_pages=result.skipped_pages,
        resumed_pages=result.resumed_pages,
        manifest_count=len(manifests),
        output=str(args.output),
    )
    return 0


def _run_embedding(
    args: argparse.Namespace,
    settings: ScraperSettings,
    logger: logging.Logger,
) -> int:
    chunks = read_chunking_manifests(args.input)
    chunks = _filter_chunking_manifests(chunks, args.document_ids)
    if not chunks:
        raise InputDataError("nenhum documento selecionado para embeddings")
    previous_snapshot = (
        read_embedding_manifests(args.output, missing_ok=True) if args.document_ids else []
    )
    storage = create_artifact_storage(settings)
    result = asyncio.run(
        EmbeddingService(
            settings=settings,
            storage=storage,
            logger=logger,
        ).run(chunks, force=bool(args.force))
    )
    if result.failed_count > 0 or len(result.manifests) != len(chunks):
        log_event(
            logger,
            logging.ERROR,
            "embedding_run_failed",
            attempted_count=result.attempted_count,
            embedded_count=result.embedded_count,
            resumed_count=result.resumed_count,
            unchanged_count=result.unchanged_count,
            failed_count=result.failed_count,
        )
        return 1

    manifests = (
        _merge_embedding_manifests(previous_snapshot, result.manifests)
        if args.document_ids
        else result.manifests
    )
    write_models_atomic(args.output, manifests)
    log_event(
        logger,
        logging.INFO,
        "embedding_run_completed",
        attempted_count=result.attempted_count,
        embedded_count=result.embedded_count,
        resumed_count=result.resumed_count,
        unchanged_count=result.unchanged_count,
        embedded_chunks=result.embedded_chunks,
        resumed_chunks=result.resumed_chunks,
        request_count=result.request_count,
        input_token_count=result.input_token_count,
        input_character_count=result.input_character_count,
        manifest_count=len(manifests),
        output=str(args.output),
    )
    return 0


def _run_indexing(
    args: argparse.Namespace,
    settings: ScraperSettings,
    logger: logging.Logger,
) -> int:
    embeddings = read_embedding_manifests(args.input)
    embeddings = _filter_embedding_manifests(embeddings, args.document_ids)
    if not embeddings:
        raise InputDataError("nenhum documento selecionado para indexação")
    storage = create_artifact_storage(settings)
    result = asyncio.run(
        KnowledgeIndexService(
            settings=settings,
            storage=storage,
            logger=logger,
        ).run(embeddings, force=bool(args.force))
    )
    if result.failed or result.manifest is None:
        log_event(
            logger,
            logging.ERROR,
            "knowledge_index_run_failed",
            document_count=len(embeddings),
            error_code=result.error_code,
        )
        return 1

    write_knowledge_index_manifest(args.output, result.manifest)
    log_event(
        logger,
        logging.INFO,
        "knowledge_index_run_completed",
        corpus_version=result.manifest.corpus_version,
        index_version=result.manifest.index_version,
        document_count=result.manifest.document_count,
        chunk_count=result.manifest.chunk_count,
        built=result.built,
        unchanged=result.unchanged,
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


def _filter_download_manifests(
    manifests: list[DownloadManifest],
    selected_ids: list[str] | None,
) -> list[DownloadManifest]:
    if not selected_ids:
        return manifests
    selected = set(selected_ids)
    available = {manifest.document_id for manifest in manifests}
    missing = sorted(selected - available)
    if missing:
        raise InputDataError(f"document_id não encontrado: {', '.join(missing)}")
    return [manifest for manifest in manifests if manifest.document_id in selected]


def _merge_extraction_manifests(
    previous: list[ExtractionManifest],
    current: tuple[ExtractionManifest, ...],
) -> tuple[ExtractionManifest, ...]:
    by_id = {manifest.document_id: manifest for manifest in previous}
    by_id.update({manifest.document_id: manifest for manifest in current})
    return tuple(by_id[document_id] for document_id in sorted(by_id))


def _filter_extraction_manifests(
    manifests: list[ExtractionManifest],
    selected_ids: list[str] | None,
) -> list[ExtractionManifest]:
    if not selected_ids:
        return manifests
    selected = set(selected_ids)
    available = {manifest.document_id for manifest in manifests}
    missing = sorted(selected - available)
    if missing:
        raise InputDataError(f"document_id não encontrado: {', '.join(missing)}")
    return [manifest for manifest in manifests if manifest.document_id in selected]


def _merge_chunking_manifests(
    previous: list[ChunkingManifest],
    current: tuple[ChunkingManifest, ...],
) -> tuple[ChunkingManifest, ...]:
    by_id = {manifest.document_id: manifest for manifest in previous}
    by_id.update({manifest.document_id: manifest for manifest in current})
    return tuple(by_id[document_id] for document_id in sorted(by_id))


def _filter_chunking_manifests(
    manifests: list[ChunkingManifest],
    selected_ids: list[str] | None,
) -> list[ChunkingManifest]:
    if not selected_ids:
        return manifests
    selected = set(selected_ids)
    available = {manifest.document_id for manifest in manifests}
    missing = sorted(selected - available)
    if missing:
        raise InputDataError(f"document_id não encontrado: {', '.join(missing)}")
    return [manifest for manifest in manifests if manifest.document_id in selected]


def _merge_embedding_manifests(
    previous: list[EmbeddingManifest],
    current: tuple[EmbeddingManifest, ...],
) -> tuple[EmbeddingManifest, ...]:
    by_id = {manifest.document_id: manifest for manifest in previous}
    by_id.update({manifest.document_id: manifest for manifest in current})
    return tuple(by_id[document_id] for document_id in sorted(by_id))


def _filter_embedding_manifests(
    manifests: list[EmbeddingManifest],
    selected_ids: list[str] | None,
) -> list[EmbeddingManifest]:
    if not selected_ids:
        return manifests
    selected = set(selected_ids)
    available = {manifest.document_id for manifest in manifests}
    missing = sorted(selected - available)
    if missing:
        raise InputDataError(f"document_id não encontrado: {', '.join(missing)}")
    return [manifest for manifest in manifests if manifest.document_id in selected]


def run() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    run()
