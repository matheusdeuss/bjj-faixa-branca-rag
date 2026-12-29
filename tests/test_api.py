"""Testes offline da API FastAPI e do frontend estático via TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from bjj_rag.api import create_app
from bjj_rag.config import RagConfig
from bjj_rag.models import SourceChunk
from bjj_rag.pipeline import BjjRagPipeline


def test_frontend_health_and_suggestions() -> None:
    pipeline = BjjRagPipeline(
        config=RagConfig(),
        retrieve_fn=lambda _q, _k: [],
        generate_fn=lambda _s, _u: "",
    )
    client = TestClient(create_app(pipeline))

    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "Assistente de Fundamentos de BJJ" in html_res.text

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    payload = health_res.json()
    assert payload["status"] == "ok"
    assert payload["chat_model"] == "gpt-4o-mini"
    assert payload["default_top_k"] == 3

    sug_res = client.get("/api/suggestions")
    assert sug_res.status_code == 200
    assert len(sug_res.json()["suggestions"]) >= 3


def test_ask_endpoint_returns_answer_and_sources() -> None:
    pipeline = BjjRagPipeline(
        config=RagConfig(),
        retrieve_fn=lambda _q, _k: [
            SourceChunk(
                source="manual_posicoes_faixa_branca_jiu_jitsu.pdf",
                page=3,
                content="A faixa branca tem até 4 graus, conquistados a cada 4 a 6 meses.",
            )
        ],
        generate_fn=lambda _s, _u: "A faixa branca tem até 4 graus (p. 3).",
    )
    client = TestClient(create_app(pipeline))

    res = client.post(
        "/api/ask",
        json={"question": "Quantos graus tem a faixa branca?", "top_k": 2},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == "A faixa branca tem até 4 graus (p. 3)."
    assert body["top_k"] == 2
    assert len(body["sources"]) == 1
    assert body["sources"][0]["page"] == 3


def test_ask_endpoint_returns_503_when_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = TestClient(create_app(BjjRagPipeline(config=RagConfig())))

    res = client.post("/api/ask", json={"question": "Qual o primeiro rolamento?"})
    assert res.status_code == 503
    assert "OPENAI_API_KEY" in res.json()["detail"]


def test_ask_endpoint_returns_502_json_on_provider_failure() -> None:
    def failing_generate(_sys: str, _usr: str) -> str:
        raise TimeoutError("upstream timeout")

    pipeline = BjjRagPipeline(
        config=RagConfig(),
        retrieve_fn=lambda _q, _k: [
            SourceChunk(
                source="manual_posicoes_faixa_branca_jiu_jitsu.pdf",
                page=1,
                content="Trecho de contexto válido.",
            )
        ],
        generate_fn=failing_generate,
    )
    client = TestClient(create_app(pipeline))

    res = client.post("/api/ask", json={"question": "Qual o primeiro rolamento?"})
    assert res.status_code == 502
    assert res.headers["content-type"].startswith("application/json")
    assert "TimeoutError" in res.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "a" * 1001},
        {"question": "Pergunta válida", "top_k": 0},
        {"question": "Pergunta válida", "top_k": 11},
    ],
)
def test_ask_endpoint_returns_422_for_invalid_inputs(payload: dict[str, object]) -> None:
    pipeline = BjjRagPipeline(
        config=RagConfig(),
        retrieve_fn=lambda _q, _k: [],
        generate_fn=lambda _s, _u: "",
    )
    client = TestClient(create_app(pipeline))

    res = client.post("/api/ask", json=payload)
    assert res.status_code == 422


def test_create_app_defers_invalid_env_until_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BJJ_RAG_TOP_K", "nao-e-numero")
    app_instance = create_app()
    client = TestClient(app_instance)

    res = client.get("/api/health")
    assert res.status_code == 500
    assert "Configuração de ambiente inválida" in res.json()["detail"]
