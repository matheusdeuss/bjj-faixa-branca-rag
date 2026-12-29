"""Backend FastAPI + interface web estática para o assistente RAG de BJJ."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from bjj_rag.config import RagConfig
from bjj_rag.pipeline import BjjRagPipeline, MissingApiKeyError
from bjj_rag.prompt import SUGGESTED_QUESTIONS

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceChunkResponse(BaseModel):
    source: str
    page: int | None
    content: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceChunkResponse]
    model: str
    top_k: int


class HealthResponse(BaseModel):
    status: str
    api_key_configured: bool
    pdf_exists: bool
    pdf_name: str
    chat_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    default_top_k: int


def create_app(pipeline: BjjRagPipeline | None = None) -> FastAPI:
    """Cria a aplicação FastAPI com inicialização lazy e injeção para testes offline."""
    pipeline_state: dict[str, BjjRagPipeline | None] = {"instance": pipeline}
    init_lock = threading.Lock()

    def get_pipeline() -> BjjRagPipeline:
        if pipeline_state["instance"] is not None:
            return pipeline_state["instance"]
        with init_lock:
            if pipeline_state["instance"] is None:
                try:
                    pipeline_state["instance"] = BjjRagPipeline(RagConfig.from_env())
                except ValueError as exc:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Configuração de ambiente inválida: {exc}",
                    ) from exc
            return pipeline_state["instance"]

    application = FastAPI(
        title="BJJ Faixa Branca RAG",
        description="Assistente RAG de fundamentos de Jiu-Jitsu fundamentado em manual PDF.",
        version="0.2.0",
    )

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        cfg = get_pipeline().config
        return HealthResponse(
            status="ok",
            api_key_configured=bool(os.getenv("OPENAI_API_KEY", "").strip()),
            pdf_exists=cfg.pdf_path.exists(),
            pdf_name=cfg.pdf_path.name,
            chat_model=cfg.chat_model,
            embedding_model=cfg.embedding_model,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            default_top_k=cfg.top_k,
        )

    @application.get("/api/suggestions")
    def suggestions() -> dict[str, list[str]]:
        return {"suggestions": SUGGESTED_QUESTIONS}

    @application.post("/api/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        rag = get_pipeline()
        try:
            result = rag.ask(payload.question, top_k=payload.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except MissingApiKeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Erro ao consultar o provedor de IA ({type(exc).__name__}). "
                    "Verifique a chave da OpenAI, limites de uso ou tente novamente."
                ),
            ) from exc

        return AskResponse(
            question=result.question,
            answer=result.answer,
            sources=[
                SourceChunkResponse(
                    source=src.source,
                    page=src.page,
                    content=src.content,
                )
                for src in result.sources
            ],
            model=result.model,
            top_k=result.top_k,
        )

    return application


app = create_app()


def main() -> None:
    """Ponto de entrada CLI (`bjj-rag-web`) para subir o servidor local."""
    import uvicorn

    host = os.getenv("BJJ_RAG_HOST", "127.0.0.1")
    port = int(os.getenv("BJJ_RAG_PORT", "8000"))
    uvicorn.run("bjj_rag.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
