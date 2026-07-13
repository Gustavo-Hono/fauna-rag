from __future__ import annotations

import logging
from pathlib import Path

import pytest

from fauna_rag_scraper.models import SourceConfig


@pytest.fixture
def source() -> SourceConfig:
    return SourceConfig(
        id="icmbio-livro-vermelho",
        name="Livro Vermelho 2018",
        publisher="ICMBio",
        category="livro-vermelho",
        allowed_domains=["www.gov.br"],
        start_urls=["https://www.gov.br/icmbio/livro-vermelho"],
    )


@pytest.fixture
def fixture_dir() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def quiet_logger() -> logging.Logger:
    logger = logging.getLogger("fauna-rag-tests")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger
