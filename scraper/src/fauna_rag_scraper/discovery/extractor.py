"""Extração determinística de links para documentos PDF."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from fauna_rag_scraper.discovery.urls import (
    UrlPolicyError,
    canonicalize_pdf_url,
    has_pdf_hint,
    require_allowed_url,
)
from fauna_rag_scraper.identity import document_id_for
from fauna_rag_scraper.models import DiscoveredDocument, SourceConfig

_WHITESPACE = re.compile(r"\s+")
_SCRIPT_SOURCE = re.compile(r"<script\b[^>]*\bsrc\s*=", re.IGNORECASE)
_PROBE_TEXT = re.compile(r"\b(?:pdf|baixar|download)\b", re.IGNORECASE)
_PROBE_PATH = re.compile(r"/(?:download|arquivo|documento)(?:/|$)", re.IGNORECASE)
_EMPTY_MOUNT = re.compile(
    r"<(?:div|main)\b[^>]*\bid=[\"'](?:app|root|__next)[\"'][^>]*>\s*</(?:div|main)>",
    re.IGNORECASE,
)
_EXPLICIT_JS = (
    "enable javascript",
    "javascript is required",
    "javascript required",
    "ative o javascript",
    "habilite o javascript",
)
_BLOCK_MARKERS = {
    "captcha": ("g-recaptcha", "hcaptcha", "cf-chl-captcha", ">captcha<"),
    "login_required": (
        'type="password"',
        "login obrigatório",
        "faça login para continuar",
        "sign in to continue",
    ),
    "explicit_block": (
        "access denied",
        "acesso negado",
        "acesso bloqueado",
        "request blocked",
        "forbidden request",
    ),
}
_VOLUME_PATTERNS = {
    "mamiferos": re.compile(r"\bmamiferos?\b"),
    "aves": re.compile(r"\baves?\b"),
    "repteis": re.compile(r"\brepteis?\b"),
    "anfibios": re.compile(r"\banfibios?\b"),
    "peixes": re.compile(r"\bpeixes?\b"),
    "invertebrados": re.compile(r"\binvertebrados?\b"),
}


@dataclass(frozen=True, slots=True)
class Anchor:
    href: str
    text: str
    title: str
    mime_type: str | None
    download: bool


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.anchors: list[Anchor] = []
        self._href: str | None = None
        self._title = ""
        self._mime_type: str | None = None
        self._download = False
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() != "a":
            return
        attributes = {key.casefold(): value or "" for key, value in attrs}
        attribute_names = {key.casefold() for key, _value in attrs}
        self._href = attributes.get("href")
        self._title = attributes.get("title", "")
        self._mime_type = attributes.get("type") or None
        self._download = "download" in attribute_names
        self._text_parts = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "a":
            self._finish_anchor()

    def finish(self) -> list[Anchor]:
        self._finish_anchor()
        return self.anchors

    def _finish_anchor(self) -> None:
        if self._href is None:
            return
        self.anchors.append(
            Anchor(
                href=self._href,
                text=_clean_text(" ".join(self._text_parts)),
                title=_clean_text(self._title),
                mime_type=self._mime_type,
                download=self._download,
            )
        )
        self._href = None
        self._title = ""
        self._mime_type = None
        self._download = False
        self._text_parts = []


def extract_anchors(html: str) -> list[Anchor]:
    parser = _AnchorParser()
    parser.feed(html)
    parser.close()
    return parser.finish()


def detect_block_reason(html: str) -> str | None:
    """Detecta CAPTCHA, autenticação obrigatória e bloqueio explícito."""

    folded = html.casefold()
    for reason, markers in _BLOCK_MARKERS.items():
        if any(marker in folded for marker in markers):
            return reason
    return None


def requires_javascript(html: str) -> bool:
    """Usa sinais conservadores para decidir se renderização é necessária."""

    folded = html.casefold()
    if any(marker in folded for marker in _EXPLICIT_JS):
        return True
    return bool(_EMPTY_MOUNT.search(html) and _SCRIPT_SOURCE.search(html))


def extract_probe_candidates(
    *,
    html: str,
    page_url: str,
    source: SourceConfig,
) -> list[str]:
    """Seleciona links ambíguos com indícios fortes de download PDF."""

    candidates: list[str] = []
    seen_urls: set[str] = set()
    for anchor in extract_anchors(html):
        try:
            resolved = canonicalize_pdf_url(anchor.href, base_url=page_url)
            candidate_url = require_allowed_url(resolved, source.allowed_domains)
        except UrlPolicyError:
            continue
        if has_pdf_hint(candidate_url, mime_type=anchor.mime_type):
            continue
        if not _should_probe(anchor, candidate_url) or candidate_url in seen_urls:
            continue
        seen_urls.add(candidate_url)
        candidates.append(candidate_url)
    return candidates


def extract_documents(
    *,
    html: str,
    page_url: str,
    source: SourceConfig,
    discovered_at: datetime,
    verified_pdf_urls: dict[str, str] | None = None,
) -> list[DiscoveredDocument]:
    """Transforma anchors PDF permitidos em registros normalizados."""

    documents: list[DiscoveredDocument] = []
    seen_urls: set[str] = set()
    verified = verified_pdf_urls or {}

    for anchor in extract_anchors(html):
        try:
            resolved = canonicalize_pdf_url(anchor.href, base_url=page_url)
            candidate_url = require_allowed_url(resolved, source.allowed_domains)
            if has_pdf_hint(candidate_url, mime_type=anchor.mime_type):
                pdf_url = candidate_url
            elif candidate_url in verified:
                verified_url = canonicalize_pdf_url(verified[candidate_url], base_url=page_url)
                pdf_url = require_allowed_url(verified_url, source.allowed_domains)
            else:
                continue
        except UrlPolicyError:
            continue

        if pdf_url in seen_urls:
            continue
        seen_urls.add(pdf_url)

        anchor_text = anchor.text or anchor.title
        title = anchor_text or _title_from_url(pdf_url)
        documents.append(
            DiscoveredDocument(
                document_id=document_id_for(source.id, pdf_url),
                schema_version=1,
                source_id=source.id,
                title=title,
                publisher=source.publisher,
                source_page_url=page_url,
                pdf_url=pdf_url,
                anchor_text=anchor_text,
                category=source.category,
                volume=_infer_volume(f"{title} {pdf_url}"),
                discovered_at=discovered_at,
            )
        )

    return documents


def _should_probe(anchor: Anchor, url: str) -> bool:
    label = f"{anchor.text} {anchor.title}"
    path = urlsplit(url).path
    return anchor.download or bool(_PROBE_TEXT.search(label) or _PROBE_PATH.search(path))


def _clean_text(value: str) -> str:
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", value)).strip()


def _title_from_url(url: str) -> str:
    filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    without_extension = re.sub(r"(?i)\.pdf$", "", filename)
    return _clean_text(without_extension.replace("_", " ").replace("-", " ")) or "Documento PDF"


def _infer_volume(value: str) -> str | None:
    folded = (
        unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii").casefold()
    )
    for volume, pattern in _VOLUME_PATTERNS.items():
        if pattern.search(folded):
            return volume
    return None
