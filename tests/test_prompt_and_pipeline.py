"""Testes unitários offline do prompt e do BjjRagPipeline."""

from __future__ import annotations

import pytest

from bjj_rag.config import RagConfig
from bjj_rag.models import SourceChunk
from bjj_rag.pipeline import BjjRagPipeline, MissingApiKeyError
from bjj_rag.prompt import SYSTEM_PROMPT, build_user_prompt, format_context


def test_format_context_and_user_prompt() -> None:
    chunks = [
        SourceChunk(
            source="manual_posicoes_faixa_branca_jiu_jitsu.pdf",
            page=2,
            content="A faixa branca possui até 4 graus.",
        )
    ]
    formatted = format_context(chunks)
    assert "[Trecho 1 | manual_posicoes_faixa_branca_jiu_jitsu.pdf | página 2]" in formatted
    assert "A faixa branca possui até 4 graus." in formatted

    prompt = build_user_prompt("Quantos graus tem a faixa branca?", chunks)
    assert "Quantos graus tem a faixa branca?" in prompt
    assert "Contexto recuperado do manual:" in prompt


def test_pipeline_ask_with_injected_dependencies() -> None:
    captured: dict[str, object] = {}

    def fake_retrieve(question: str, top_k: int) -> list[SourceChunk]:
        captured["question"] = question
        captured["top_k"] = top_k
        return [
            SourceChunk(
                source="manual_posicoes_faixa_branca_jiu_jitsu.pdf",
                page=1,
                content=(
                    "O rolamento lateral (queda de lado) é um dos quatro rolamentos essenciais."
                ),
            )
        ]

    def fake_generate(system_prompt: str, user_prompt: str) -> str:
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        return "O rolamento lateral é um dos quatro rolamentos essenciais (p. 1)."

    pipeline = BjjRagPipeline(
        config=RagConfig(top_k=3),
        retrieve_fn=fake_retrieve,
        generate_fn=fake_generate,
    )
    result = pipeline.ask("  Qual um dos rolamentos essenciais?  ", top_k=2)

    assert captured["question"] == "Qual um dos rolamentos essenciais?"
    assert captured["top_k"] == 2
    assert captured["system_prompt"] == SYSTEM_PROMPT
    assert "rolamento lateral" in str(captured["user_prompt"])
    assert result.top_k == 2
    assert len(result.sources) == 1
    assert result.sources[0].page == 1
    assert "rolamento lateral" in result.answer


def test_pipeline_handles_empty_retrieval_without_calling_llm() -> None:
    llm_called = False

    def fake_generate(_sys: str, _usr: str) -> str:
        nonlocal llm_called
        llm_called = True
        return "não deveria ser chamado"

    pipeline = BjjRagPipeline(
        retrieve_fn=lambda _q, _k: [],
        generate_fn=fake_generate,
    )
    result = pipeline.ask("Assunto fora do manual")
    assert not llm_called
    assert result.sources == []
    assert "Não encontrei trechos relevantes" in result.answer


def test_pipeline_validation_and_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = BjjRagPipeline(retrieve_fn=lambda _q, _k: [], generate_fn=lambda _s, _u: "")
    with pytest.raises(ValueError):
        pipeline.ask("   ")
    with pytest.raises(ValueError):
        pipeline.ask("Pergunta válida", top_k=0)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    real_pipeline = BjjRagPipeline(config=RagConfig())
    with pytest.raises(MissingApiKeyError):
        real_pipeline.ask("Qual a base da guarda fechada?")
