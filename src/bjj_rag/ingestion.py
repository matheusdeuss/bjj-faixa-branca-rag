"""Ingestão do manual em PDF, divisão em chunks e normalização de metadados."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bjj_rag.models import SourceChunk


def normalize_page_number(raw_page: Any) -> int | None:
    """Converte o índice 0-based do PyPDFLoader para página 1-based legível."""
    if raw_page is None or isinstance(raw_page, bool):
        return None
    try:
        return int(raw_page) + 1
    except (TypeError, ValueError):
        return None


def documents_to_source_chunks(documents: Sequence[Any]) -> list[SourceChunk]:
    """Converte objetos Document do LangChain em ``SourceChunk`` tipados."""
    chunks: list[SourceChunk] = []
    for doc in documents:
        metadata = getattr(doc, "metadata", {}) or {}
        raw_source = str(metadata.get("source", "manual_posicoes_faixa_branca_jiu_jitsu.pdf"))
        source_name = Path(raw_source).name
        page = normalize_page_number(metadata.get("page"))
        content = str(getattr(doc, "page_content", "")).strip()
        chunks.append(SourceChunk(source=source_name, page=page, content=content))
    return chunks


def load_and_split_pdf(
    pdf_path: Path,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 120,
) -> list[Any]:
    """Carrega o manual PDF e divide o texto em chunks configuráveis."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Manual PDF não encontrado em: {pdf_path}")

    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)
