"""Modelos de dados para trechos recuperados e respostas fundamentadas."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceChunk:
    """Trecho recuperado do manual de BJJ usado como contexto."""

    source: str
    page: int | None
    content: str


@dataclass(frozen=True)
class RagAnswer:
    """Resposta gerada pelo pipeline RAG acompanhada das citações recuperadas."""

    question: str
    answer: str
    sources: list[SourceChunk]
    model: str
    top_k: int
