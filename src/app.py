from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from chatbot_service import DomainChatbotService
from project_paths import (
    EVAL_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    STATIC_DIR,
    STORAGE_DIR,
    TEMPLATES_DIR,
)
from schemas import ChatRequest, ChatResponse
from semantic_search import abrir_collection, buscar_documentos_unicos


app = FastAPI(
    title="BioQuant AI Assistant",
    description=(
        "Entrega parcial do projeto Capstone: chatbot especializado em Quantitative Biology, "
        "com front-end web, API funcional e resposta parcial baseada em busca semântica."
    ),
    version="1.0.0-partial",
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

chatbot = DomainChatbotService()


# Arquivos reaproveitados do projeto original. Eles continuam úteis para o RAG.
DOCUMENTS_CHUNKS = PROCESSED_DIR / "documents_chunks.jsonl"
AUDITED_CHUNKS = PROCESSED_DIR / "documents_chunks_audited.jsonl"
VECTOR_JSONL = PROCESSED_DIR / "documents_chunks_vector_analysis.jsonl"
AUDIT_REPORT_JSON = REPORTS_DIR / "chunk_quality_audit_report.json"
VECTOR_REPORT_JSON = REPORTS_DIR / "vector_analysis_report.json"
SEARCH_EVAL_REPORT_JSON = REPORTS_DIR / "search_evaluation_report.json"
SEARCH_EVAL_QUERIES_JSON = EVAL_DIR / "search_eval_queries.json"


# Comentado para esta entrega parcial:
# - execução de scripts pelo front-end;
# - análise PCA/KMeans/DBSCAN;
# - painel completo de relatórios técnicos.
# Esses recursos ficam nos arquivos originais e podem voltar na entrega final, mas o foco
# desta etapa é: domínio definido + front bonito + API + fluxo prompt -> resposta.


def _format_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _safe_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _file_info(path: Path) -> dict:
    return {
        "exists": path.exists(),
        "path": str(path),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "updated_at": _format_iso(path.stat().st_mtime) if path.exists() else None,
    }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "project": "BioQuant AI Assistant",
        "domain": "Quantitative Biology",
    }


@app.get("/api/project-info")
def project_info():
    return {
        "name": "BioQuant AI Assistant",
        "domain": "Quantitative Biology",
        "stage": "partial_delivery",
        "front_end": "HTML/CSS/JavaScript served by FastAPI",
        "api": "FastAPI",
        "knowledge_base": "PDFs in data/raw processed into ChromaDB",
        "current_generation_mode": "partial_rag_mock",
        "future_generation_mode": "Gemini API with retrieved context",
        "main_endpoint": "POST /api/chat",
        "swagger": "/docs",
    }


@app.get("/api/system/status")
def system_status():
    return {
        "storage_exists": STORAGE_DIR.exists(),
        "documents_chunks": _file_info(DOCUMENTS_CHUNKS),
        "audited_chunks": _file_info(AUDITED_CHUNKS),
        "vector_analysis_chunks": _file_info(VECTOR_JSONL),
        "audit_report": _file_info(AUDIT_REPORT_JSON),
        "vector_report": _file_info(VECTOR_REPORT_JSON),
        "search_evaluation_report": _file_info(SEARCH_EVAL_REPORT_JSON),
        "search_eval_queries": _file_info(SEARCH_EVAL_QUERIES_JSON),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    """
    Endpoint principal da entrega parcial.

    Recebe um prompt do front-end e devolve uma resposta em JSON. Nesta etapa, a
    resposta é uma simulação RAG: a API busca trechos no ChromaDB e monta uma
    explicação simples baseada nesses trechos. A chamada real ao Gemini fica para
    a próxima fase do Capstone.
    """
    return chatbot.generate_response(prompt=payload.prompt, top_k=payload.top_k)


@app.get("/api/search")
def search_evidence(
    query: str = Query(..., min_length=2, description="Consulta semântica no domínio."),
    top_k: int = Query(5, ge=1, le=12),
):
    """
    Endpoint reaproveitado do projeto original para auditoria da busca semântica.
    Ele não é a interação principal do usuário final, mas ajuda a demonstrar que
    o chatbot recupera documentos antes de responder.
    """
    try:
        collection = abrir_collection()
    except Exception as exc:
        message = str(exc)
        status_code = 400 if exc.__class__.__name__ == "NotFoundError" else 500
        raise HTTPException(status_code=status_code, detail=f"Erro ao abrir ChromaDB: {message}")

    results = buscar_documentos_unicos(
        collection=collection,
        consulta=query,
        n_resultados_finais=top_k,
        n_busca_inicial=max(20, top_k * 4),
    )

    return {
        "query": query,
        "domain": "Quantitative Biology",
        "count": len(results),
        "results": results,
    }


@app.get("/api/reports/summary")
def reports_summary():
    """
    Resumo leve dos relatórios já existentes.

    O painel completo de relatórios ficou fora do front desta entrega parcial para
    não desviar o foco do chatbot. Este endpoint mantém rastreabilidade técnica.
    """
    return {
        "quality_audit": _safe_json(AUDIT_REPORT_JSON),
        "vector_analysis": _safe_json(VECTOR_REPORT_JSON),
        "search_evaluation": _safe_json(SEARCH_EVAL_REPORT_JSON),
    }
