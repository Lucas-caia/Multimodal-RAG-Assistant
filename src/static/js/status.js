import { getSystemStatus, probeVectorDatabase, repairSystem } from "./api.js";

const state = {
  lastReport: null,
  repairing: false,
};

export async function loadSystemStatus({ probeDatabase = true, silent = false } = {}) {
  const button = document.getElementById("system-button");
  const label = document.getElementById("system-label");
  const tooltip = document.getElementById("system-tooltip");
  const repairLog = document.getElementById("repair-log");

  setButtonState("loading");
  label.textContent = "Sistema";
  tooltip.textContent = "Verificando componentes...";
  if (!silent) repairLog.textContent = "";

  try {
    const status = await getSystemStatus();
    let vectorProbe = null;

    if (probeDatabase) {
      try {
        const result = await probeVectorDatabase();
        vectorProbe = {
          ok: true,
          detail: `Busca semântica respondeu com ${result.count ?? 0} resultado(s).`,
        };
      } catch (error) {
        vectorProbe = {
          ok: false,
          detail: error.message || "Falha ao consultar a base vetorial.",
        };
      }
    }

    const report = buildStatusReport(status, vectorProbe);
    state.lastReport = report;
    renderStatus(report);
    return report;
  } catch (error) {
    const fallback = {
      ok: false,
      summary: "API indisponível",
      tooltip: `FALTA · API FastAPI: ${error.message || error}`,
      items: [{ name: "API FastAPI", ok: false, detail: error.message || "Falha de conexão." }],
    };

    state.lastReport = fallback;
    renderStatus(fallback);
    return fallback;
  }
}

export async function handleSystemButtonClick() {
  const repairLog = document.getElementById("repair-log");
  const current = state.lastReport || await loadSystemStatus({ probeDatabase: true });

  if (state.repairing) return;

  if (current.ok) {
    repairLog.textContent = "Tudo pronto.";
    await loadSystemStatus({ probeDatabase: true, silent: true });
    return;
  }

  state.repairing = true;
  setButtonState("loading");
  repairLog.textContent = "Executando correção automática...";

  try {
    const result = await repairSystem();
    const completed = (result.actions || []).filter((action) => action.status === "completed").length;
    const failed = (result.actions || []).filter((action) => action.status === "failed").length;
    const skipped = (result.actions || []).filter((action) => action.status === "skipped").length;

    await loadSystemStatus({ probeDatabase: true, silent: true });

    if (result.ok) {
      repairLog.textContent = `Correção concluída. ${completed} etapa(s) executada(s).`;
    } else {
      const unresolved = (result.unresolved || []).join(" | ");
      repairLog.textContent = `Correção parcial. Executadas: ${completed}. Ignoradas: ${skipped}. Falhas: ${failed}. ${unresolved}`;
    }
  } catch (error) {
    repairLog.textContent = `Falha na correção automática: ${error.message || error}`;
    await loadSystemStatus({ probeDatabase: true, silent: true });
  } finally {
    state.repairing = false;
  }
}

function buildStatusReport(status, vectorProbe) {
  const geminiConfigured = Boolean(status?.gemini?.configured);
  const lmStudioAvailable = Boolean(status?.lm_studio?.available);
  const lmStudioEnabled = status?.lm_studio?.enabled !== false;
  const rawCount = Number(status?.raw_files?.count || 0);
  const chunksExist = Boolean(status?.documents_chunks?.exists);
  const auditedChunksExist = Boolean(status?.audited_chunks?.exists);
  const vectorDbStatus = status?.vector_database || {};
  const vectorDbOk = vectorProbe ? vectorProbe.ok === true : Boolean(vectorDbStatus.ok);
  const vectorCount = Number(vectorDbStatus.count || 0);
  const reportsExist = Boolean(status?.audit_report?.exists || status?.vector_report?.exists || status?.search_evaluation_report?.exists);
  const llmOk = geminiConfigured || lmStudioAvailable;

  const items = [
    {
      name: "Provedor LLM",
      ok: llmOk,
      detail: llmOk
        ? providerDetail(status, geminiConfigured, lmStudioAvailable, lmStudioEnabled)
        : providerErrorDetail(status, lmStudioEnabled),
    },
    {
      name: "Documentos brutos",
      ok: rawCount > 0,
      detail: rawCount > 0 ? `${rawCount} arquivo(s) encontrado(s) em data/raw.` : "Nenhum PDF, TXT ou MD encontrado em data/raw.",
    },
    {
      name: "Chunks processados",
      ok: chunksExist,
      detail: chunksExist ? fileDetail(status.documents_chunks) : "documents_chunks.jsonl ainda não foi gerado.",
    },
    {
      name: "Chunks auditados",
      ok: auditedChunksExist,
      detail: auditedChunksExist ? fileDetail(status.audited_chunks) : "documents_chunks_audited.jsonl ainda não foi gerado.",
    },
    {
      name: "Base vetorial",
      ok: vectorDbOk,
      detail: vectorDbOk
        ? `${vectorCount || "Coleção"} registro(s) indexado(s). ${vectorProbe?.detail || ""}`.trim()
        : vectorProbe?.detail || vectorDbStatus.error || "ChromaDB ainda não está indexado.",
    },
    {
      name: "Relatórios técnicos",
      ok: reportsExist,
      detail: reportsExist ? "Pelo menos um relatório técnico foi encontrado." : "Relatórios ainda não foram gerados.",
    },
  ];

  const essentialOk = llmOk && rawCount > 0 && chunksExist && auditedChunksExist && vectorDbOk;
  const missing = items.filter((item) => !item.ok);

  return {
    ok: essentialOk,
    summary: essentialOk ? "Sistema pronto" : `${missing.length} pendência(s)`,
    tooltip: buildTooltip(items, essentialOk),
    items,
  };
}

function providerDetail(status, geminiConfigured, lmStudioAvailable, lmStudioEnabled) {
  const parts = [];
  if (geminiConfigured) {
    parts.push(`Gemini configurado. Modelo: ${status.gemini?.text_model || "padrão"}.`);
  } else {
    parts.push(`Gemini indisponível: ${status?.gemini?.error || "GEMINI_API_KEY ausente."}`);
  }

  if (!lmStudioEnabled) {
    parts.push("LM Studio desativado por configuração.");
  } else if (lmStudioAvailable) {
    parts.push(`LM Studio disponível em ${status.lm_studio?.base_url || "URL local"}. Modelo: ${status.lm_studio?.model || "carregado"}.`);
  } else {
    parts.push(`LM Studio indisponível: ${status?.lm_studio?.error || "servidor local não respondeu."}`);
  }

  return parts.join(" ");
}

function providerErrorDetail(status, lmStudioEnabled) {
  const geminiError = status?.gemini?.error || "GEMINI_API_KEY ausente ou inválida.";
  const lmStudioError = lmStudioEnabled
    ? status?.lm_studio?.error || "LM Studio não respondeu. Inicie o servidor local no LM Studio."
    : "LM Studio desativado por configuração.";
  return `Gemini: ${geminiError} LM Studio: ${lmStudioError}`;
}

function renderStatus(report) {
  const button = document.getElementById("system-button");
  const label = document.getElementById("system-label");
  const tooltip = document.getElementById("system-tooltip");
  const statusList = document.getElementById("status-list");

  setButtonState(report.ok ? "ok" : "error");
  label.textContent = report.ok ? "Sistema OK" : "Sistema";
  tooltip.textContent = report.tooltip;
  button.title = report.tooltip;

  statusList.innerHTML = "";
  report.items.forEach((item) => {
    const row = document.createElement("div");
    row.className = `status-item${item.ok ? "" : " status-item--bad"}`;
    row.textContent = `${item.ok ? "OK" : "FALTA"} · ${item.name}`;
    row.title = item.detail;
    statusList.appendChild(row);
  });
}

function setButtonState(stateName) {
  const button = document.getElementById("system-button");
  button.classList.remove("system-button--ok", "system-button--error", "system-button--loading");
  button.classList.add(`system-button--${stateName}`);
}

function buildTooltip(items, ok) {
  const header = ok
    ? "Sistema pronto. Clique para revalidar."
    : "Há pendências. Clique para tentar resolver automaticamente.";
  const body = items
    .map((item) => `${item.ok ? "OK" : "FALTA"} · ${item.name}: ${item.detail}`)
    .join("\n");
  return `${header}\n\n${body}`;
}

function fileDetail(fileInfo) {
  const size = Number(fileInfo?.size_bytes || 0);
  const kb = Math.max(1, Math.round(size / 1024));
  const updated = fileInfo?.updated_at ? ` Atualizado: ${fileInfo.updated_at}` : "";
  return `Encontrado (${kb} KB).${updated}`;
}
