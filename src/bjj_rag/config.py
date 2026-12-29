"""Configuração tipada do pipeline RAG carregada a partir de variáveis de ambiente."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PDF_PATH = Path("data/manual_posicoes_faixa_branca_jiu_jitsu.pdf")
DEFAULT_PERSIST_DIR = Path("chroma_manual_posicoes_faixa_branca_jiu_jitsu")


@dataclass(frozen=True)
class RagConfig:
    """Parâmetros de ingestão, chunking, retrieval e geração."""

    pdf_path: Path = DEFAULT_PDF_PATH
    persist_dir: Path = DEFAULT_PERSIST_DIR
    chunk_size: int = 500
    chunk_overlap: int = 120
    top_k: int = 3
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size deve ser maior que zero.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap deve satisfazer 0 <= chunk_overlap < chunk_size.")
        if self.top_k < 1:
            raise ValueError("top_k deve ser >= 1.")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature deve estar entre 0.0 e 2.0.")

    @classmethod
    def from_env(cls) -> RagConfig:
        """Lê a configuração a partir do ambiente (opcionalmente carregando .env)."""
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        return cls(
            pdf_path=Path(os.getenv("BJJ_RAG_PDF_PATH", str(DEFAULT_PDF_PATH))),
            persist_dir=Path(os.getenv("BJJ_RAG_PERSIST_DIR", str(DEFAULT_PERSIST_DIR))),
            chunk_size=int(os.getenv("BJJ_RAG_CHUNK_SIZE", "500")),
            chunk_overlap=int(os.getenv("BJJ_RAG_CHUNK_OVERLAP", "120")),
            top_k=int(os.getenv("BJJ_RAG_TOP_K", "3")),
            embedding_model=os.getenv("BJJ_RAG_EMBEDDING_MODEL", "text-embedding-3-small"),
            chat_model=os.getenv("BJJ_RAG_CHAT_MODEL", "gpt-4o-mini"),
            temperature=float(os.getenv("BJJ_RAG_TEMPERATURE", "0.0")),
        )
