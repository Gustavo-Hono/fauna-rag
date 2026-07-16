from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import pytest

import fauna_rag_scraper.cli as cli
from fauna_rag_scraper.downloading.models import DownloadManifest, DownloadRun
from fauna_rag_scraper.models import DiscoveredDocument, DiscoveryRun, SourceConfig


class FakeService:
    result: ClassVar[DiscoveryRun] = DiscoveryRun(
        documents=(),
        processed_pages=1,
        failed_pages=0,
        browser_fallbacks=0,
    )

    def __init__(self, **_: object) -> None:
        pass

    async def discover(self, sources: list[SourceConfig]) -> DiscoveryRun:
        assert sources
        return self.result


def _source() -> SourceConfig:
    return SourceConfig(
        id="fonte",
        name="Fonte",
        publisher="ICMBio",
        category="teste",
        allowed_domains=["www.gov.br"],
        start_urls=["https://www.gov.br/icmbio"],
    )


class FakeDownloadService:
    fail: ClassVar[bool] = False
    seen_document_ids: ClassVar[list[str]] = []

    def __init__(self, **_: object) -> None:
        pass

    async def run(self, documents: list[DiscoveredDocument]) -> DownloadRun:
        type(self).seen_document_ids = [document.document_id for document in documents]
        if self.fail:
            return DownloadRun(
                manifests=(),
                attempted_count=len(documents),
                downloaded_count=0,
                unchanged_count=0,
                failed_count=len(documents),
            )
        manifests = tuple(_manifest(document) for document in documents)
        return DownloadRun(
            manifests=manifests,
            attempted_count=len(documents),
            downloaded_count=len(documents),
            unchanged_count=0,
            failed_count=0,
        )


class FakeArtifactStorage:
    def __init__(self, **_: object) -> None:
        pass


class FakePdfDownloader:
    def __init__(self, **_: object) -> None:
        pass


def _document(
    document_id: str = "fonte-0123456789abcdef",
) -> DiscoveredDocument:
    return DiscoveredDocument(
        schema_version=1,
        document_id=document_id,
        source_id="fonte",
        title="Documento",
        publisher="ICMBio",
        source_page_url="https://www.gov.br/icmbio/pagina",
        pdf_url=f"https://www.gov.br/icmbio/{document_id}.pdf",
        anchor_text="Documento",
        category="teste",
        volume=None,
        discovered_at=datetime(2026, 7, 11, tzinfo=UTC),
    )


def _manifest(document: DiscoveredDocument) -> DownloadManifest:
    return DownloadManifest(
        schema_version=2,
        document_id=document.document_id,
        source_id=document.source_id,
        title=document.title,
        publisher=document.publisher,
        source_page_url=document.source_page_url,
        pdf_url=document.pdf_url,
        resolved_pdf_url=document.pdf_url,
        category=document.category,
        volume=document.volume,
        storage_provider="s3",
        storage_uri=f"s3://bucket/raw/pdfs/{document.document_id}/{'a' * 64}.pdf",
        storage_version_token='"object-etag"',
        storage_etag='"object-etag"',
        storage_crc32c="AAAAAA==",
        sha256="a" * 64,
        content_length=9,
        etag='"source-etag"',
        last_modified=None,
        discovered_at=document.discovered_at,
        downloaded_at=datetime(2026, 7, 11, tzinfo=UTC),
    )


def test_cli_success_code_and_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "result.jsonl"
    written: list[Path] = []

    monkeypatch.setattr(cli, "DiscoveryService", FakeService)
    monkeypatch.setattr(cli, "load_sources", lambda _path, _source_id: [_source()])
    monkeypatch.setattr(
        cli,
        "write_documents_atomic",
        lambda path, _documents: written.append(path),
    )

    result = cli.main(["discover", "--config", "unused.yaml", "--output", str(output)])

    assert result == 0
    assert written == [output]


def test_cli_does_not_replace_output_when_all_pages_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "result.jsonl"
    FakeService.result = DiscoveryRun(
        documents=(),
        processed_pages=0,
        failed_pages=1,
        browser_fallbacks=0,
    )
    monkeypatch.setattr(cli, "DiscoveryService", FakeService)
    monkeypatch.setattr(cli, "load_sources", lambda _path, _source_id: [_source()])

    def forbidden_writer(_path: Path, _documents: object) -> None:
        raise AssertionError("writer não deveria ser chamado")

    monkeypatch.setattr(cli, "write_documents_atomic", forbidden_writer)

    try:
        result = cli.main(["discover", "--config", "unused.yaml", "--output", str(output)])
    finally:
        FakeService.result = DiscoveryRun(
            documents=(),
            processed_pages=1,
            failed_pages=0,
            browser_fallbacks=0,
        )

    assert result == 1


def test_cli_does_not_replace_output_when_source_is_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "result.jsonl"
    FakeService.result = DiscoveryRun(
        documents=(),
        processed_pages=1,
        failed_pages=0,
        browser_fallbacks=0,
        incomplete_sources=("fonte",),
    )
    monkeypatch.setattr(cli, "DiscoveryService", FakeService)
    monkeypatch.setattr(cli, "load_sources", lambda _path, _source_id: [_source()])

    def forbidden_writer(_path: Path, _documents: object) -> None:
        raise AssertionError("writer não deveria ser chamado")

    monkeypatch.setattr(cli, "write_documents_atomic", forbidden_writer)

    try:
        result = cli.main(["discover", "--config", "unused.yaml", "--output", str(output)])
    finally:
        FakeService.result = DiscoveryRun(
            documents=(),
            processed_pages=1,
            failed_pages=0,
            browser_fallbacks=0,
        )

    assert result == 1


def test_cli_returns_configuration_error_for_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"

    result = cli.main(["discover", "--config", str(missing)])

    assert result == 1


def test_argparse_keeps_exit_code_two_for_invalid_usage() -> None:
    with pytest.raises(SystemExit) as error:
        cli.main([])

    assert error.value.code == 2


def _install_download_fakes(
    monkeypatch: pytest.MonkeyPatch,
    documents: list[DiscoveredDocument],
) -> None:
    monkeypatch.setenv("STORAGE_BUCKET", "bucket")
    monkeypatch.setattr(cli, "load_sources", lambda *_args: [_source()])
    monkeypatch.setattr(
        cli,
        "read_discovered_documents",
        lambda _path: documents,
    )
    monkeypatch.setattr(cli, "create_artifact_storage", lambda _settings: FakeArtifactStorage())
    monkeypatch.setattr(cli, "PdfDownloader", FakePdfDownloader)
    monkeypatch.setattr(cli, "DownloadService", FakeDownloadService)


def test_download_cli_filters_document_and_writes_snapshot_only_on_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _document()
    other = _document("fonte-fedcba9876543210")
    output = tmp_path / "downloaded.jsonl"
    written: list[tuple[Path, tuple[DownloadManifest, ...]]] = []
    _install_download_fakes(monkeypatch, [selected, other])
    previous_manifest = _manifest(other)
    monkeypatch.setattr(
        cli,
        "read_download_manifests",
        lambda _path, *, missing_ok: [previous_manifest],
    )
    monkeypatch.setattr(
        cli,
        "write_models_atomic",
        lambda path, models: written.append((path, tuple(models))),
    )

    result = cli.main(
        [
            "download",
            "--config",
            "unused.yaml",
            "--input",
            "unused.jsonl",
            "--output",
            str(output),
            "--document-id",
            selected.document_id,
        ]
    )

    assert result == 0
    assert FakeDownloadService.seen_document_ids == [selected.document_id]
    assert len(written) == 1
    written_path, manifests = written[0]
    assert written_path == output
    assert {manifest.document_id for manifest in manifests} == {
        selected.document_id,
        other.document_id,
    }


def test_download_cli_preserves_snapshot_when_any_document_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "downloaded.jsonl"
    _install_download_fakes(monkeypatch, [_document()])
    FakeDownloadService.fail = True

    def forbidden_writer(_path: Path, _models: object) -> None:
        raise AssertionError("writer should not be called")

    monkeypatch.setattr(cli, "write_models_atomic", forbidden_writer)
    try:
        result = cli.main(
            [
                "download",
                "--config",
                "unused.yaml",
                "--input",
                "unused.jsonl",
                "--output",
                str(output),
            ]
        )
    finally:
        FakeDownloadService.fail = False

    assert result == 1


def test_download_cli_rejects_unknown_document_before_creating_storage_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "load_sources", lambda *_args: [_source()])
    monkeypatch.setattr(
        cli,
        "read_discovered_documents",
        lambda _path: [_document()],
    )

    def forbidden_storage(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("storage client should not be created")

    monkeypatch.setattr(cli, "create_artifact_storage", forbidden_storage)

    result = cli.main(["download", "--document-id", "fonte-fedcba9876543210"])

    assert result == 1


def test_download_cli_rejects_empty_input_before_creating_storage_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "load_sources", lambda *_args: [_source()])
    monkeypatch.setattr(cli, "read_discovered_documents", lambda _path: [])

    def forbidden_storage(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("storage client should not be created")

    monkeypatch.setattr(cli, "create_artifact_storage", forbidden_storage)

    result = cli.main(["download"])

    assert result == 1
