"""Deterministic identity shared by discovery and download."""

from __future__ import annotations

import hashlib

_MAX_DOCUMENT_ID_LENGTH = 128


class DocumentIdentityError(ValueError):
    """The source and canonical PDF URL cannot form a safe document ID."""


def document_id_for(source_id: str, canonical_pdf_url: str) -> str:
    """Build an ID that is stable while the canonical source URL is stable."""

    digest = hashlib.sha256(canonical_pdf_url.encode("utf-8")).hexdigest()[:16]
    document_id = f"{source_id}-{digest}"
    if len(document_id) > _MAX_DOCUMENT_ID_LENGTH:
        raise DocumentIdentityError("source_id is too long for document identity")
    return document_id
