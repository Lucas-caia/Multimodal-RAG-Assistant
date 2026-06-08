from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from chatbot_service import DomainChatbotService
from gemini import GeminiMedia
from project_paths import (
    EVAL_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    STATIC_DIR,
    STORAGE_DIR,
    TEMPLATES_DIR,
)
from schemas import ChatRequest, ChatResponse, GenerateAudioRequest, GenerateImageRequest
from semantic_search import abrir_collection, buscar_documentos_unicos


app = FastAPI(
    title="BioQuant AI Assistant",
    description=(
        "Assistente especializado em Quantitative Biology com RAG, Gemini, entrada multimodal "
        "e geração de imagem/áudio."
    ),
    version="2.0.0-gemini",
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

chatbot = DomainChatbotService()


DOCUMENTS_CHUNKS = PROCESSED_DIR / "documents_chunks.jsonl"
AUDITED_CHUNKS = PROCESSED_DIR / "documents_chunks_audited.jsonl"
VECTOR_JSONL = PROCESSED_DIR / "documents_chunks_vector_analysis.jsonl"
AUDIT_REPORT_JSON = REPORTS_DIR / "chunk_quality_audit_report.json"
VECTOR_REPORT_JSON = REPORTS_DIR / "vector_analysis_report.json"
SEARCH_EVAL_REPORT_JSON = REPORTS_DIR / "search_evaluation_report.json"
SEARCH_EVAL_QUERIES_JSON = EVAL_DIR / "search_eval_queries.json"

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_AUDIO_BYTES = 20 * 1024 * 1024
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
ALLOWED_AUDIO_MIMES = {
    "audio/mpeg",
    "audio/mp3",
    "audio/wav",
    "audio/x-wav",
    "audio/webm",
    "audio/ogg",
    "audio/mp4",
    "audio/m4a",
    "audio/x-m4a",
}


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


async def _read_upload(
    upload: UploadFile | None,
    *,
    allowed_mimes: set[str],
    max_bytes: int,
    label: str,
) -> GeminiMedia | None:
    if upload is None or not upload.filename:
        return None

    mime_type = upload.content_type or "application/octet-stream"
    if mime_type not in allowed_mimes:
        raise HTTPException(
            status_code=415,
            detail=f"Tipo de {label} não suportado: {mime_type}",
        )

    data = await upload.read()
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Arquivo de {label} excede o limite de {max_bytes // (1024 * 1024)} MB.",
        )

    return GeminiMedia(data=data, mime_type=mime_type, filename=upload.filename)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.get("/api/health")
def health():
    gemini_status = chatbot.status()
    return {
        "status": "ok",
        "project": "BioQuant AI Assistant",
        "domain": "Quantitative Biology",
        "generation_mode": "gemini",
        "gemini_configured": gemini_status.get("configured", False),
    }


@app.get("/api/project-info")
def project_info():
    return {
        "name": "BioQuant AI Assistant",
        "domain": "Quantitative Biology",
        "stage": "gemini_integration",
        "front_end": "HTML/CSS/JavaScript served by FastAPI",
        "api": "FastAPI",
        "knowledge_base": "PDFs in data/raw processed into ChromaDB",
        "current_generation_mode": "Gemini API + optional RAG context",
        "main_endpoint": "POST /api/chat",
        "multimodal_endpoint": "POST /api/chat/multimodal",
        "image_generation_endpoint": "POST /api/generate/image",
        "audio_generation_endpoint": "POST /api/generate/audio",
        "swagger": "/docs",
        "gemini": chatbot.status(),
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
        "gemini": chatbot.status(),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    """Chat textual com Gemini.

    Este endpoint substitui a antiga simulação RAG. Agora a resposta final é gerada
    pelo Gemini. Quando o ChromaDB tiver dados, os trechos recuperados entram como contexto.
    """
    return chatbot.generate_response(
        prompt=payload.prompt,
        top_k=payload.top_k,
        generate_image=payload.generate_image,
        generate_audio=payload.generate_audio,
    )


@app.post("/api/chat/multimodal", response_model=ChatResponse)
async def chat_multimodal(
    prompt: str = Form(..., min_length=2, max_length=4000),
    top_k: int = Form(4, ge=1, le=8),
    generate_image: bool = Form(False),
    generate_audio: bool = Form(False),
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
):
    """Chat multimodal com Gemini.

    Recebe texto + imagem e/ou áudio em multipart/form-data. Também pode pedir ao Gemini
    para retornar uma imagem educacional e/ou uma narração em áudio.
    """
    image_media = await _read_upload(
        image,
        allowed_mimes=ALLOWED_IMAGE_MIMES,
        max_bytes=MAX_IMAGE_BYTES,
        label="imagem",
    )
    audio_media = await _read_upload(
        audio,
        allowed_mimes=ALLOWED_AUDIO_MIMES,
        max_bytes=MAX_AUDIO_BYTES,
        label="áudio",
    )

    return chatbot.generate_response(
        prompt=prompt,
        top_k=top_k,
        image=image_media,
        audio=audio_media,
        generate_image=generate_image,
        generate_audio=generate_audio,
    )


@app.post("/api/generate/image", response_model=ChatResponse)
def generate_image(payload: GenerateImageRequest):
    """Gera uma imagem educacional com Gemini Image."""
    return chatbot.generate_image_only(payload.prompt)


@app.post("/api/generate/audio", response_model=ChatResponse)
def generate_audio(payload: GenerateAudioRequest):
    """Gera áudio/narração com Gemini TTS."""
    return chatbot.generate_audio_only(payload.text)


@app.get("/api/search")
def search_evidence(
    query: str = Query(..., min_length=2, description="Consulta semântica no domínio."),
    top_k: int = Query(5, ge=1, le=12),
):
    """Endpoint de auditoria da busca semântica."""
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
    """Resumo leve dos relatórios já existentes."""
    return {
        "quality_audit": _safe_json(AUDIT_REPORT_JSON),
        "vector_analysis": _safe_json(VECTOR_REPORT_JSON),
        "search_evaluation": _safe_json(SEARCH_EVAL_REPORT_JSON),
    }
