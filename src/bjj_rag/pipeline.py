"""Pipeline modular de RAG com suporte a injeção de dependências para testes offline."""

from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Callable
from typing import Any

from bjj_rag.config import RagConfig
from bjj_rag.ingestion import documents_to_source_chunks, load_and_split_pdf
from bjj_rag.models import RagAnswer, SourceChunk
from bjj_rag.prompt import SYSTEM_PROMPT, build_user_prompt

RetrieveFn = Callable[[str, int], list[SourceChunk]]
GenerateFn = Callable[[str, str], str]


class MissingApiKeyError(RuntimeError):
    """Lançada quando OPENAI_API_KEY não está configurada para inferência real."""


class BjjRagPipeline:
    """Orquestra ingestão, recuperação top-k no ChromaDB e geração fundamentada."""

    def __init__(
        self,
        config: RagConfig | None = None,
        *,
        retrieve_fn: RetrieveFn | None = None,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.config = config or RagConfig.from_env()
        self._retrieve_fn = retrieve_fn
        self._generate_fn = generate_fn
        self._vectorstore: Any | None = None
        self._llm: Any | None = None
        self._index_lock = threading.Lock()

    def _require_api_key(self) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise MissingApiKeyError(
                "OPENAI_API_KEY não configurada. Copie .env.example para .env "
                "e defina sua chave da OpenAI antes de fazer perguntas."
            )
        return api_key

    def _build_embeddings(self) -> Any:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=self.config.embedding_model,
            api_key=self._require_api_key(),
        )

    def ensure_index(self, *, force_rebuild: bool = False) -> int | None:
        """Carrega o índice ChromaDB existente ou indexa o PDF do zero.

        Retorna a quantidade de chunks quando o índice é construído/reconstruído,
        ou ``None`` quando um índice persistido é reutilizado.
        """
        if self._retrieve_fn is not None:
            return None

        self._require_api_key()
        with self._index_lock:
            if self._vectorstore is not None and not force_rebuild:
                return None

            from langchain_community.vectorstores import Chroma

            persist_dir = self.config.persist_dir
            if force_rebuild and persist_dir.exists():
                shutil.rmtree(persist_dir)
                self._vectorstore = None

            embeddings = self._build_embeddings()
            has_persisted_index = persist_dir.exists() and any(persist_dir.iterdir())
            if has_persisted_index and not force_rebuild:
                self._vectorstore = Chroma(
                    persist_directory=str(persist_dir),
                    embedding_function=embeddings,
                )
                return None

            chunks = load_and_split_pdf(
                self.config.pdf_path,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )
            self._vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=str(persist_dir),
            )
            return len(chunks)

    def _retrieve(self, question: str, top_k: int) -> list[SourceChunk]:
        if self._retrieve_fn is not None:
            return self._retrieve_fn(question, top_k)

        self.ensure_index(force_rebuild=False)
        assert self._vectorstore is not None
        retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )
        docs = retriever.invoke(question)
        return documents_to_source_chunks(docs)

    def _generate(self, system_prompt: str, user_prompt: str) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(system_prompt, user_prompt)

        if self._llm is None:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                model=self.config.chat_model,
                temperature=self.config.temperature,
                api_key=self._require_api_key(),
            )

        response = self._llm.invoke(
            [
                ("system", system_prompt),
                ("human", user_prompt),
            ]
        )
        content = getattr(response, "content", response)
        return str(content).strip()

    def ask(self, question: str, *, top_k: int | None = None) -> RagAnswer:
        """Executa o fluxo RAG completo: recupera trechos e gera resposta citada."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("A pergunta não pode estar vazia.")

        k = top_k if top_k is not None else self.config.top_k
        if k < 1:
            raise ValueError("top_k deve ser >= 1.")

        sources = self._retrieve(cleaned_question, k)
        if not sources:
            return RagAnswer(
                question=cleaned_question,
                answer="Não encontrei trechos relevantes no manual para responder a essa pergunta.",
                sources=[],
                model=self.config.chat_model,
                top_k=k,
            )

        user_prompt = build_user_prompt(cleaned_question, sources)
        answer_text = self._generate(SYSTEM_PROMPT, user_prompt)
        return RagAnswer(
            question=cleaned_question,
            answer=answer_text,
            sources=sources,
            model=self.config.chat_model,
            top_k=k,
        )
