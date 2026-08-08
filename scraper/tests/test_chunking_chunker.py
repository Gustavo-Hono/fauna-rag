from __future__ import annotations

from itertools import pairwise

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
