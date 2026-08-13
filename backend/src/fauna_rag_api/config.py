"""Configuração do backend de retrieval."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from fauna_rag_scraper.config import ConfigurationError, ScraperSettings


class ApiSettings(ScraperSettings):
    """Reutiliza storage e embedding do pipeline e acrescenta limites da API."""

    api_host: str = Field(default="127.0.0.1", min_length=1, validation_alias="API_HOST")
    api_port: int = Field(default=8000, ge=1, le=65535, validation_alias="API_PORT")
    retrieval_cache_directory: Path = Field(
        default=Path("data/local-cache/retrieval"),
        validation_alias="RETRIEVAL_CACHE_DIRECTORY",
    )
    retrieval_top_k: int = Field(default=20, ge=1, le=100, validation_alias="RETRIEVAL_TOP_K")
    min_retrieval_score: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        validation_alias="MIN_RETRIEVAL_SCORE",
    )

    def require_query_embedding_project(self) -> str:
        try:
            return self.require_google_cloud_project()
        except ConfigurationError as error:
            raise ConfigurationError(
                "GOOGLE_CLOUD_PROJECT é obrigatório para o backend de retrieval"
            ) from error
