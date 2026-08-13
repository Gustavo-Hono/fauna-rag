"""Divisão determinística de páginas, com limites e overlap em tokens estimados."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_PARAGRAPH_BOUNDARY = re.compile(r"\n\s*\n+")
_SENTENCE_BOUNDARY = re.compile(r"[.!?](?:[\"')\]]*)\s+")
_SCIENTIFIC_NAME = re.compile(r"\b[A-Z][a-z]{2,}\s+(?:spp?\.(?=\s|$)|[a-z][a-z-]{2,}\b)")
_COMMON_NAME_LINE = re.compile(
    r"(?im)^\s*nomes?\s+(?:comum|comuns|popular|populares)\s*[:\-\u2013]\s*([^\n]+)$"
)
_NAME_SEPARATOR = re.compile(r"\s*[,;]\s*")
_SCIENTIFIC_NAME_FALSE_GENERA = {
    "Brasil",
    "Como",
    "Dados",
    "Esta",
    "Este",
    "Figura",
    "Fonte",
    "Instituto",
    "Lista",
    "Livro",
    "Nome",
    "Nomes",
    "Página",
    "Para",
    "Segundo",
    "Tabela",
    "Uma",
    "Volume",
}


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    target_tokens: int = 800
    max_tokens: int = 900
    overlap_tokens: int = 120

    def __post_init__(self) -> None:
        if self.target_tokens <= 0 or self.max_tokens <= 0:
            raise ValueError("limites de chunk devem ser positivos")
        if self.target_tokens > self.max_tokens:
            raise ValueError("target_tokens não pode exceder max_tokens")
        if self.overlap_tokens < 0 or self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens deve ser menor que target_tokens")


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    text: str
    estimated_token_count: int
    common_names: tuple[str, ...]
    scientific_names: tuple[str, ...]
    section: str | None


class PageChunker:
    """Cria chunks dentro de uma página, sem misturar páginas físicas."""

    def __init__(self, config: ChunkingConfig) -> None:
        self.config = config

    def split(self, text: str) -> tuple[ChunkDraft, ...]:
        source = text.strip()
        tokens = list(_TOKEN.finditer(source))
        if not tokens:
            return ()

        boundaries = _boundary_token_indexes(source, tokens)
        chunks: list[ChunkDraft] = []
        start = 0
        while start < len(tokens):
            remaining = len(tokens) - start
            if remaining <= self.config.max_tokens:
                end = len(tokens)
            else:
                desired = start + self.config.target_tokens
                ceiling = min(start + self.config.max_tokens, len(tokens))
                floor = min(start + max(1, self.config.target_tokens // 2), ceiling)
                candidates = [index for index in boundaries if floor <= index <= ceiling]
                end = (
                    min(candidates, key=lambda index: (abs(index - desired), -index))
                    if candidates
                    else desired
                )

            chunk_text = source[tokens[start].start() : tokens[end - 1].end()].strip()
            chunks.append(
                ChunkDraft(
                    text=chunk_text,
                    estimated_token_count=end - start,
                    common_names=_common_names(chunk_text),
                    scientific_names=_scientific_names(chunk_text),
                    section=(
                        _section_at(source, tokens[start].start()) or _leading_section(chunk_text)
                    ),
                )
            )
            if end == len(tokens):
                break
            next_start = end - self.config.overlap_tokens
            start = max(start + 1, next_start)
        return tuple(chunks)


def estimate_tokens(text: str) -> int:
    """Estimativa local e determinística; não representa tokenizer de um modelo externo."""

    return sum(1 for _match in _TOKEN.finditer(text))


def _boundary_token_indexes(source: str, tokens: list[re.Match[str]]) -> tuple[int, ...]:
    token_ends = [token.end() for token in tokens]
    character_boundaries = [match.start() for match in _PARAGRAPH_BOUNDARY.finditer(source)]
    character_boundaries.extend(match.end() for match in _SENTENCE_BOUNDARY.finditer(source))
    indexes = {bisect.bisect_right(token_ends, boundary) for boundary in character_boundaries}
    return tuple(sorted(index for index in indexes if 0 < index < len(tokens)))


def _scientific_names(text: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            match.group(0)
            for match in _SCIENTIFIC_NAME.finditer(text)
            if match.group(0).split(maxsplit=1)[0] not in _SCIENTIFIC_NAME_FALSE_GENERA
        )
    )


def _common_names(text: str) -> tuple[str, ...]:
    names: list[str] = []
    for match in _COMMON_NAME_LINE.finditer(text):
        for candidate in _NAME_SEPARATOR.split(match.group(1)):
            normalized = candidate.strip().strip(".")
            if 1 < len(normalized) <= 100 and normalized not in names:
                names.append(normalized)
    return tuple(names)


def _section_at(source: str, start_character: int) -> str | None:
    section: str | None = None
    prefix = source[:start_character]
    for paragraph in _PARAGRAPH_BOUNDARY.split(prefix):
        candidate = " ".join(paragraph.split()).strip().rstrip(":")
        if _is_heading(candidate):
            section = candidate
    return section


def _leading_section(text: str) -> str | None:
    for paragraph in _PARAGRAPH_BOUNDARY.split(text):
        candidate = " ".join(paragraph.split()).strip().rstrip(":")
        if _is_heading(candidate):
            return candidate
        if candidate:
            return None
    return None


def _is_heading(value: str) -> bool:
    if not value or len(value) > 160 or estimate_tokens(value) > 12:
        return False
    letters = [character for character in value if character.isalpha()]
    return bool(letters) and sum(character.isupper() for character in letters) / len(letters) >= 0.8
