"""Modelos compartilhados pelo estágio de descoberta."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from fauna_rag_scraper.discovery.urls import is_allowed_url, normalize_domain

_SAFE_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9-]{0,126}[a-z0-9])?$"


class SourceConfig(BaseModel):
    """Fonte oficial que o scraper está autorizado a acessar."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Annotated[
        str,
        Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=111),
    ]
    name: Annotated[str, Field(min_length=1)]
    publisher: Annotated[str, Field(min_length=1)]
    category: Annotated[str, Field(min_length=1)]
    allowed_domains: Annotated[list[str], Field(min_length=1)]
    start_urls: Annotated[list[str], Field(min_length=1)]
    accepted_document_types: list[Literal["pdf"]] = Field(default_factory=lambda: ["pdf"])
    browser_fallback: bool = True
    expected_min_documents: Annotated[int, Field(ge=1)] | None = None

    @model_validator(mode="after")
    def validate_source_policy(self) -> SourceConfig:
        domains = [normalize_domain(domain) for domain in self.allowed_domains]
        if len(domains) != len(set(domains)):
            raise ValueError("allowed_domains contém valores duplicados")

        for url in self.start_urls:
            if not is_allowed_url(url, domains):
                raise ValueError(f"start_url fora da allowlist: {url}")

        object.__setattr__(self, "allowed_domains", domains)
        return self


class SourcesConfig(BaseModel):
    """Documento de configuração contendo todas as fontes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: Annotated[list[SourceConfig], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_unique_ids(self) -> SourcesConfig:
        ids = [source.id for source in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("ids de fontes devem ser únicos")
        return self


class DiscoveredDocument(BaseModel):
    """Registro público gravado em documents-discovered.jsonl."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: Annotated[str, Field(pattern=_SAFE_ID_PATTERN, max_length=128)]
    schema_version: Literal[1]
    source_id: Annotated[str, Field(pattern=_SAFE_ID_PATTERN, max_length=111)]
    title: str
    publisher: str
    source_page_url: str
    pdf_url: str
    anchor_text: str
    category: str
    volume: str | None
    discovered_at: AwareDatetime


@dataclass(frozen=True, slots=True)
class PageResponse:
    """Representação pequena e mockável de uma página obtida."""

    body: str
    final_url: str
    status_code: int
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Resultado de uma inspeção HTTP leve de um link candidato."""

    is_pdf: bool
    final_url: str
    status_code: int


@dataclass(frozen=True, slots=True)
class PageOutcome:
    """Resultado interno de uma URL inicial."""

    source_order: int
    url_order: int
    documents: tuple[DiscoveredDocument, ...] = ()
    processed: bool = False
    used_browser: bool = False
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class DiscoveryRun:
    """Resumo de uma execução completa de descoberta."""

    documents: tuple[DiscoveredDocument, ...]
    processed_pages: int
    failed_pages: int
    browser_fallbacks: int
    incomplete_sources: tuple[str, ...] = ()
