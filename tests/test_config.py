"""Testes unitários de configuração e ingestão de metadados."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from bjj_rag.config import RagConfig
from bjj_rag.ingestion import documents_to_source_chunks, normalize_page_number


def test_rag_config_defaults_and_validation() -> None:
    cfg = RagConfig()
    assert cfg.chunk_size == 500
    assert cfg.chunk_overlap == 120
    assert cfg.top_k == 3
    assert cfg.chat_model == "gpt-4o-mini"
    assert cfg.embedding_model == "text-embedding-3-small"

    with pytest.raises(ValueError):
        RagConfig(chunk_size=0)
    with pytest.raises(ValueError):
        RagConfig(chunk_size=200, chunk_overlap=200)
    with pytest.raises(ValueError):
        RagConfig(top_k=0)


def test_rag_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BJJ_RAG_CHUNK_SIZE", "600")
    monkeypatch.setenv("BJJ_RAG_CHUNK_OVERLAP", "100")
    monkeypatch.setenv("BJJ_RAG_TOP_K", "4")
    monkeypatch.setenv("BJJ_RAG_CHAT_MODEL", "gpt-4o")

    cfg = RagConfig.from_env()
    assert cfg.chunk_size == 600
    assert cfg.chunk_overlap == 100
    assert cfg.top_k == 4
    assert cfg.chat_model == "gpt-4o"


def test_normalize_page_number_and_documents_conversion() -> None:
    assert normalize_page_number(0) == 1
    assert normalize_page_number(7) == 8
    assert normalize_page_number(None) is None
    assert normalize_page_number("invalid") is None
    assert normalize_page_number(True) is None

    fake_docs = [
        SimpleNamespace(
            page_content="  Rolamento lateral (queda de lado).  ",
            metadata={"source": "data/manual_posicoes_faixa_branca_jiu_jitsu.pdf", "page": 0},
        ),
        SimpleNamespace(
            page_content="Sem página definida",
            metadata={},
        ),
    ]
    chunks = documents_to_source_chunks(fake_docs)
    assert len(chunks) == 2
    assert chunks[0].source == "manual_posicoes_faixa_branca_jiu_jitsu.pdf"
    assert chunks[0].page == 1
    assert chunks[0].content == "Rolamento lateral (queda de lado)."
    assert chunks[1].page is None
