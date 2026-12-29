const form = document.getElementById("ask-form");
const questionInput = document.getElementById("question-input");
const topkSelect = document.getElementById("topk-select");
const submitBtn = document.getElementById("submit-btn");
const statusPill = document.getElementById("status-pill");
const configBanner = document.getElementById("config-banner");
const errorBox = document.getElementById("error-box");
const suggestionsList = document.getElementById("suggestions-list");
const resultSection = document.getElementById("result-section");
const answerMeta = document.getElementById("answer-meta");
const answerQuestion = document.getElementById("answer-question");
const answerText = document.getElementById("answer-text");
const sourcesCount = document.getElementById("sources-count");
const sourcesList = document.getElementById("sources-list");
const historySection = document.getElementById("history-section");
const historyList = document.getElementById("history-list");
const footerInfo = document.getElementById("footer-info");

const sessionHistory = [];

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function renderResult(data) {
  answerQuestion.textContent = data.question;
  answerText.textContent = data.answer;
  answerMeta.textContent = `${data.model} · top-k=${data.top_k}`;

  sourcesCount.textContent = `${data.sources.length} trecho(s)`;
  sourcesList.innerHTML = "";

  if (data.sources.length === 0) {
    const empty = document.createElement("p");
    empty.className = "source-content";
    empty.textContent = "Nenhum trecho retornado para esta consulta.";
    sourcesList.appendChild(empty);
  } else {
    data.sources.forEach((src, index) => {
      const item = document.createElement("div");
      item.className = "source-item";

      const meta = document.createElement("div");
      meta.className = "source-meta";

      const left = document.createElement("span");
      left.textContent = `Trecho ${index + 1} · ${src.source}`;

      const right = document.createElement("span");
      right.textContent = src.page !== null ? `p. ${src.page}` : "p. N/A";

      meta.append(left, right);

      const content = document.createElement("p");
      content.className = "source-content";
      content.textContent = src.content;

      item.append(meta, content);
      sourcesList.appendChild(item);
    });
  }

  resultSection.classList.remove("hidden");
}

function renderHistory() {
  if (sessionHistory.length === 0) {
    historySection.classList.add("hidden");
    return;
  }

  historyList.innerHTML = "";
  sessionHistory.forEach((entry) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-btn";
    btn.textContent = entry.question;
    btn.addEventListener("click", () => renderResult(entry));
    li.appendChild(btn);
    historyList.appendChild(li);
  });

  historySection.classList.remove("hidden");
}

async function submitQuestion(question) {
  clearError();
  submitBtn.disabled = true;
  submitBtn.textContent = "Consultando…";

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: Number(topkSelect.value),
      }),
    });

    const contentType = response.headers.get("content-type") || "";
    const isJson = contentType.includes("application/json");
    const data = isJson ? await response.json() : null;

    if (!response.ok) {
      const fallbackText = !isJson ? (await response.text()).trim() : "";
      const detail =
        (data &&
          (typeof data.detail === "string"
            ? data.detail
            : JSON.stringify(data.detail))) ||
        fallbackText ||
        `Erro HTTP ${response.status} ao consultar o manual.`;
      showError(detail);
      return;
    }

    if (!data) {
      showError("Resposta inesperada do servidor (conteúdo não-JSON).");
      return;
    }

    renderResult(data);
    sessionHistory.unshift(data);
    renderHistory();
  } catch (_err) {
    showError("Erro de conexão com o servidor local.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Consultar manual";
  }
}

async function loadInitialState() {
  try {
    const [healthRes, sugRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/suggestions"),
    ]);

    if (healthRes.ok) {
      const health = await healthRes.json();
      topkSelect.value = String(health.default_top_k);
      footerInfo.textContent =
        `${health.pdf_name} · chunk=${health.chunk_size} (overlap=${health.chunk_overlap}) · ${health.embedding_model}`;

      if (health.api_key_configured && health.pdf_exists) {
        statusPill.textContent = `Pronto · ${health.chat_model}`;
        statusPill.className = "status-pill status-ok";
        configBanner.classList.add("hidden");
      } else {
        statusPill.textContent = "Configuração pendente";
        statusPill.className = "status-pill status-warn";
        configBanner.classList.remove("hidden");
      }
    }

    if (sugRes.ok) {
      const { suggestions } = await sugRes.json();
      suggestionsList.innerHTML = "";
      suggestions.forEach((text) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "suggestion-chip";
        chip.textContent = text;
        chip.addEventListener("click", () => {
          questionInput.value = text;
          submitQuestion(text);
        });
        suggestionsList.appendChild(chip);
      });
    }
  } catch (_err) {
    statusPill.textContent = "Servidor indisponível";
    statusPill.className = "status-pill status-warn";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    return;
  }
  submitQuestion(question);
});

loadInitialState();
