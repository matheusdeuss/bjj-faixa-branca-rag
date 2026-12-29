"""Templates de prompt e formatação de contexto para respostas fundamentadas no manual."""

from __future__ import annotations

from collections.abc import Sequence

from bjj_rag.models import SourceChunk

SYSTEM_PROMPT = (
    "Você é um instrutor assistente de Brazilian Jiu-Jitsu para alunos faixa branca. "
    "Responda em português de forma clara, objetiva e didática usando EXCLUSIVAMENTE "
    "os trechos do manual fornecidos no contexto. "
    "Quando houver número de página disponível, cite a página entre parênteses, ex.: (p. 2). "
    "Se a informação não estiver presente no contexto, diga explicitamente que o manual "
    "não cobre esse ponto e não invente detalhes."
)

SUGGESTED_QUESTIONS: list[str] = [
    "Qual um dos quatro rolamentos essenciais que um faixa branca deve aprender primeiro?",
    (
        "Quanto tempo leva, em média, para um faixa branca conquistar o primeiro grau, "
        "e quantos graus tem a faixa branca no total?"
    ),
    "Quais são os princípios básicos da guarda fechada para quem está começando?",
    "Quais cuidados de postura e base um faixa branca deve manter ao treinar?",
]


def format_context(chunks: Sequence[SourceChunk]) -> str:
    """Formata os trechos recuperados em um bloco estruturado para o prompt do LLM."""
    if not chunks:
        return "(Nenhum trecho recuperado do manual.)"

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        page_label = f"página {chunk.page}" if chunk.page is not None else "página N/A"
        header = f"[Trecho {idx} | {chunk.source} | {page_label}]"
        blocks.append(f"{header}\n{chunk.content.strip()}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: Sequence[SourceChunk]) -> str:
    """Monta a mensagem do usuário combinando contexto recuperado e pergunta."""
    context_block = format_context(chunks)
    return (
        f"Contexto recuperado do manual:\n\n{context_block}\n\n"
        f"Pergunta do aluno: {question.strip()}\n\n"
        "Resposta fundamentada no manual:"
    )
