# bjj-faixa-branca-rag

Domain-specific **Retrieval-Augmented Generation (RAG)** assistant that answers Brazilian Jiu-Jitsu (BJJ) white-belt fundamentals questions grounded on a Portuguese PDF manual, built with **LangChain**, **ChromaDB**, and **OpenAI**.

## Architecture

```mermaid
flowchart LR
    A[PDF Manual<br/>8 pages] --> B[PyPDFLoader]
    B --> C[RecursiveCharacterTextSplitter<br/>size=500, overlap=120 -> 48 chunks]
    C --> D[OpenAIEmbeddings<br/>text-embedding-3-small]
    D --> E[(ChromaDB<br/>local persistence)]
    Q[User Question] --> F[Similarity Retriever<br/>top-k = 3]
    E --> F
    F --> G[RetrievalQA<br/>chain_type='stuff' + gpt-4o-mini]
    G --> H[Grounded Answer +<br/>Source Chunks & Pages]
```

### Pipeline Details (from `bjj-faixa-branca-rag.ipynb`)

1. **Document loading:** `PyPDFLoader` loads `manual_posicoes_faixa_branca_jiu_jitsu.pdf` (8 pages).
2. **Chunking:** `RecursiveCharacterTextSplitter` splits the text into **48 chunks** (`chunk_size=500`, `chunk_overlap=120`) to preserve context across boundaries.
3. **Embeddings & Vector Store:** Each chunk is embedded with OpenAI `text-embedding-3-small` (`OpenAIEmbeddings`) and persisted locally in **ChromaDB** at `./chroma_manual_posicoes_faixa_branca_jiu_jitsu`.
4. **Retrieval:** `vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})` retrieves the 3 most relevant chunks for each query.
5. **Generation & Citations:** `RetrievalQA.from_chain_type` (`chain_type="stuff"`, `return_source_documents=True`) injects the retrieved context into `ChatOpenAI(model="gpt-4o-mini")` and returns both the answer and the source excerpts (`source` and `page` metadata).

## Stack

| Component | Implementation |
| --- | --- |
| Language & Runtime | Python 3, Jupyter Notebook |
| Orchestration | `langchain`, `langchain-community`, `langchain-text-splitters`, `langchain-openai` |
| PDF Loader | `pypdf` (`PyPDFLoader`) |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector Store | `chromadb` (local persistence) |
| LLM | OpenAI `gpt-4o-mini` |

## Repository Structure

```text
bjj-faixa-branca-rag/
├── bjj-faixa-branca-rag.ipynb                  # End-to-end RAG notebook
├── manual_posicoes_faixa_branca_jiu_jitsu.pdf  # Domain PDF manual (PT-BR, 8 pages)
├── .gitignore                                  # Ignores generated /chroma_* directories
└── README.md
```

> `./chroma_manual_posicoes_faixa_branca_jiu_jitsu/` is created locally on first run and excluded from version control.

## How to Run

### Prerequisites

- Python 3.8+
- An OpenAI API key (`OPENAI_API_KEY`)

### 1. Install dependencies

```bash
pip install langchain langchain-community langchain-openai chromadb pypdf
```

### 2. Set your OpenAI API key

**Linux / macOS:**

```bash
export OPENAI_API_KEY="your-api-key"
```

**Windows (PowerShell):**

```powershell
$env:OPENAI_API_KEY = "your-api-key"
```

**Windows (CMD):**

```cmd
set OPENAI_API_KEY=your-api-key
```

### 3. Execute the notebook

1. Open `bjj-faixa-branca-rag.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Verify `CAMINHO_PDF` points to `manual_posicoes_faixa_branca_jiu_jitsu.pdf` (default).
3. Run the cells sequentially.

## Sample Q&A (from notebook outputs)

The knowledge base and test queries are in Portuguese:

- **Q:** *Qual um dos quatro rolamentos essenciais que um faixa branca deve aprender primeiro?*
  - **A:** *Um dos quatro rolamentos essenciais que um faixa branca deve aprender primeiro é o rolamento lateral (queda de lado).* (Grounded on `manual_posicoes_faixa_branca_jiu_jitsu.pdf`, page 1)
- **Q:** *Quanto tempo leva, em média, para um faixa branca conquistar o primeiro grau, e quantos graus tem a faixa branca no total?*
  - **A:** *Em média, leva de 4 a 6 meses de treino constante para um faixa branca conquistar o primeiro grau. A faixa branca tem um total de até 4 graus, que são indicados por fitas pretas na ponteira da faixa.*
