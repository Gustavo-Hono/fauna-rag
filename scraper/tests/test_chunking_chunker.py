from __future__ import annotations

from itertools import pairwise

import pytest

from fauna_rag_scraper.chunking.chunker import (
    ChunkingConfig,
    PageChunker,
    estimate_tokens,
)


def test_chunks_are_bounded_deterministic_and_overlap() -> None:
    text = "\n\n".join(
        " ".join(f"palavra{index}" for index in range(start, start + 8))
        for start in range(0, 32, 8)
    )
    chunker = PageChunker(ChunkingConfig(target_tokens=10, max_tokens=12, overlap_tokens=3))

    first = chunker.split(text)
    second = chunker.split(text)

    assert first == second
    assert len(first) > 1
    assert all(chunk.estimated_token_count <= 12 for chunk in first)
    for previous, current in pairwise(first):
        assert previous.text.split()[-3:] == current.text.split()[:3]


def test_preserves_paragraphs_and_extracts_only_explicit_species_metadata() -> None:
    text = (
        "AMEAÇAS\n\n"
        "Nome comum: onça-pintada; jaguar\n\n"
        "Panthera onca sofre com perda de habitat. Leopardus spp. também ocorre no Brasil."
    )
    chunker = PageChunker(ChunkingConfig(target_tokens=80, max_tokens=90, overlap_tokens=10))

    chunks = chunker.split(text)

    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].section == "AMEAÇAS"
    assert chunks[0].common_names == ("onça-pintada", "jaguar")
    assert chunks[0].scientific_names == ("Panthera onca", "Leopardus spp.")


def test_short_page_stays_in_one_chunk_and_empty_page_stays_empty() -> None:
    chunker = PageChunker(ChunkingConfig(target_tokens=10, max_tokens=12, overlap_tokens=2))

    chunks = chunker.split("Texto curto, com pontuação.")

    assert len(chunks) == 1
    assert chunks[0].estimated_token_count == estimate_tokens(chunks[0].text)
    assert chunker.split(" \n\n ") == ()


@pytest.mark.parametrize(
    "config",
    [
        {"target_tokens": 0, "max_tokens": 10, "overlap_tokens": 0},
        {"target_tokens": 11, "max_tokens": 10, "overlap_tokens": 0},
        {"target_tokens": 10, "max_tokens": 10, "overlap_tokens": -1},
        {"target_tokens": 10, "max_tokens": 10, "overlap_tokens": 10},
    ],
)
def test_rejects_invalid_chunking_limits(config: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ChunkingConfig(**config)


def test_hard_limit_and_overlap_are_token_based_without_boundaries() -> None:
    text = " ".join(f"termo{index}" for index in range(25))
    chunker = PageChunker(ChunkingConfig(target_tokens=8, max_tokens=10, overlap_tokens=3))

    chunks = chunker.split(text)

    assert [chunk.estimated_token_count for chunk in chunks] == [8, 8, 8, 10]
    assert all(estimate_tokens(chunk.text) == chunk.estimated_token_count for chunk in chunks)
    for previous, current in pairwise(chunks):
        assert previous.text.split()[-3:] == current.text.split()[:3]


def test_prefers_nearby_sentence_boundary_and_propagates_section() -> None:
    text = (
        "AMEAÇAS\n\n"
        "Um dois três quatro. Cinco seis sete oito. "
        "Nove dez onze doze. Treze catorze quinze dezesseis."
    )
    chunker = PageChunker(ChunkingConfig(target_tokens=9, max_tokens=12, overlap_tokens=2))

    chunks = chunker.split(text)

    assert len(chunks) >= 2
    assert all(chunk.estimated_token_count <= 12 for chunk in chunks)
    assert all(chunk.section == "AMEAÇAS" for chunk in chunks)
    assert chunks[0].text.endswith("oito.")


def test_metadata_extraction_is_deduplicated_and_conservative() -> None:
    text = (
        "Nome comum: onça-pintada, jaguar, onça-pintada.\n"
        "Nomes populares - suçuarana; puma\n"
        "Panthera onca e Panthera onca. Leopardus sp. Puma concolor.\n"
        "Brasil abriga espécies. Figura mostra dados. Nome científico não rotulado."
    )
    chunker = PageChunker(ChunkingConfig(target_tokens=100, max_tokens=120, overlap_tokens=10))

    chunk = chunker.split(text)[0]

    assert chunk.common_names == ("onça-pintada", "jaguar", "suçuarana", "puma")
    assert chunk.scientific_names == (
        "Panthera onca",
        "Leopardus sp.",
        "Puma concolor",
    )
    assert "Brasil abriga" not in chunk.scientific_names
    assert "Figura mostra" not in chunk.scientific_names
    assert chunk.section is None


def test_token_estimate_counts_unicode_words_and_punctuation_deterministically() -> None:
    text = "onça-pintada: ação, conservação — 2026!"

    assert estimate_tokens(text) == 10
    assert estimate_tokens(text) == estimate_tokens(text)
