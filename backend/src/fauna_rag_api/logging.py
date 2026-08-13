"""Logging JSON estruturado sem registrar perguntas ou chunks."""

from __future__ import annotations

import logging

from fauna_rag_scraper.logging import JsonFormatter


def configure_api_logging(level: str) -> logging.Logger:
    logger = logging.getLogger("fauna_rag_api")
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
