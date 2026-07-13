"""Normalização e política de URLs autorizadas."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urljoin, urlsplit, urlunsplit

_PDF_PATH_PATTERN = re.compile(r"\.pdf(?:/|$)", re.IGNORECASE)


class UrlPolicyError(ValueError):
    """URL inválida ou não autorizada."""


def normalize_domain(domain: str) -> str:
    """Normaliza um hostname cadastrado na allowlist."""

    candidate = domain.strip().rstrip(".").lower()
    if "://" in candidate or "/" in candidate or "@" in candidate or ":" in candidate:
        raise UrlPolicyError(f"domínio inválido: {domain}")
    try:
        normalized = candidate.encode("idna").decode("ascii")
    except UnicodeError as error:
        raise UrlPolicyError(f"domínio inválido: {domain}") from error
    if not normalized or "." not in normalized:
        raise UrlPolicyError(f"domínio inválido: {domain}")
    return normalized


def normalize_url(url: str, *, base_url: str | None = None) -> str:
    """Resolve e normaliza uma URL HTTP(S), removendo apenas o fragmento."""

    candidate = urljoin(base_url, url.strip()) if base_url else url.strip()
    parsed = urlsplit(candidate)

    if parsed.scheme.lower() not in {"http", "https"}:
        raise UrlPolicyError("somente URLs HTTP(S) são aceitas")
    if parsed.username is not None or parsed.password is not None:
        raise UrlPolicyError("userinfo não é permitido em URLs")
    if parsed.hostname is None:
        raise UrlPolicyError("URL sem hostname")

    try:
        hostname = parsed.hostname.rstrip(".").lower().encode("idna").decode("ascii")
        port = parsed.port
    except (UnicodeError, ValueError) as error:
        raise UrlPolicyError("hostname ou porta inválida") from error

    default_port = (parsed.scheme.lower() == "http" and port == 80) or (
        parsed.scheme.lower() == "https" and port == 443
    )
    if port is not None and not default_port:
        raise UrlPolicyError("somente portas HTTP(S) padrão são aceitas")
    netloc = hostname
    path = parsed.path or "/"
    return urlunsplit((parsed.scheme.lower(), netloc, path, parsed.query, ""))


def is_allowed_url(url: str, allowed_domains: list[str]) -> bool:
    """Verifica esquema e pertencimento exato/subdomínio à allowlist."""

    try:
        normalized = normalize_url(url)
    except UrlPolicyError:
        return False

    hostname = urlsplit(normalized).hostname
    if hostname is None:
        return False
    return any(hostname == domain or hostname.endswith(f".{domain}") for domain in allowed_domains)


def require_allowed_url(url: str, allowed_domains: list[str]) -> str:
    """Retorna a URL normalizada ou levanta erro de política."""

    normalized = normalize_url(url)
    if not is_allowed_url(normalized, allowed_domains):
        raise UrlPolicyError("hostname fora da allowlist")
    return normalized


def has_pdf_hint(url: str, *, mime_type: str | None = None) -> bool:
    """Reconhece PDF pelo caminho, por parâmetros ou pelo atributo type."""

    if mime_type and mime_type.split(";", 1)[0].strip().lower() == "application/pdf":
        return True

    try:
        parsed = urlsplit(normalize_url(url))
    except UrlPolicyError:
        return False

    if _PDF_PATH_PATTERN.search(parsed.path):
        return True
    return any(
        key.lower() in {"file", "filename", "url", "document", "download"}
        and _PDF_PATH_PATTERN.search(value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
    )


def canonicalize_pdf_url(url: str, *, base_url: str) -> str:
    """Canonicaliza variantes Plone conhecidas sem alterar queries assinadas."""

    normalized = normalize_url(url, base_url=base_url)
    parsed = urlsplit(normalized)
    match = _PDF_PATH_PATTERN.search(parsed.path)
    if not match:
        return normalized

    canonical_path = parsed.path[: match.start() + 4]
    query = parsed.query
    if query.lower() in {"getcontent=", "download=1", "download=true"}:
        query = ""
    return urlunsplit((parsed.scheme, parsed.netloc, canonical_path, query, ""))


def sanitized_url(url: str) -> str:
    """URL segura para logs, sem userinfo, query ou fragmento."""

    try:
        parsed = urlsplit(normalize_url(url))
    except UrlPolicyError:
        return "<invalid-url>"
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
