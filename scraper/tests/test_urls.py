from __future__ import annotations

import pytest

from fauna_rag_scraper.discovery.urls import (
    UrlPolicyError,
    canonicalize_pdf_url,
    has_pdf_hint,
    is_allowed_url,
    normalize_url,
    require_allowed_url,
)


def test_normalize_url_resolves_relative_and_removes_fragment() -> None:
    result = normalize_url(
        "../arquivo.pdf#page=2",
        base_url="https://WWW.GOV.BR:443/icmbio/publicacoes/pagina",
    )

    assert result == "https://www.gov.br/icmbio/arquivo.pdf"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.gov.br/icmbio", True),
        ("https://sub.www.gov.br/icmbio", True),
        ("https://evilwww.gov.br/icmbio", False),
        ("https://www.gov.br:8443/icmbio", False),
        ("https://www.gov.br.evil.example/icmbio", False),
        ("ftp://www.gov.br/arquivo.pdf", False),
    ],
)
def test_allowlist_requires_exact_domain_boundary(url: str, expected: bool) -> None:
    assert is_allowed_url(url, ["www.gov.br"]) is expected


def test_userinfo_is_rejected() -> None:
    with pytest.raises(UrlPolicyError):
        require_allowed_url("https://token@www.gov.br/arquivo.pdf", ["www.gov.br"])


def test_canonicalize_known_plone_pdf_variant() -> None:
    result = canonicalize_pdf_url(
        "../volume.pdf/@@download/file",
        base_url="https://www.gov.br/icmbio/publicacoes/pagina",
    )

    assert result == "https://www.gov.br/icmbio/volume.pdf"


@pytest.mark.parametrize(
    ("url", "mime_type"),
    [
        ("https://www.gov.br/ARQUIVO.PDF", None),
        ("https://www.gov.br/download?file=arquivo.pdf", None),
        ("https://www.gov.br/documento/123", "application/pdf; charset=binary"),
    ],
)
def test_pdf_hints(url: str, mime_type: str | None) -> None:
    assert has_pdf_hint(url, mime_type=mime_type)
