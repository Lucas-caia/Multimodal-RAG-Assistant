from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from chatbot_service import DomainChatbotService, get_domain_collection
from evaluation_service import EvaluationService
from gemini import GeminiMedia
from project_paths import (
    EVAL_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    REPORTS_DIR,
    SRC_DIR,
    STATIC_DIR,
    STORAGE_DIR,
    TEMPLATES_DIR,
)
from schemas import ChatRequest, ChatResponse, EvaluationRequest, EvaluationResponse, GenerateAudioRequest, GenerateImageRequest
from semantic_search import abrir_collection, buscar_documentos_unicos
from session_store import DEFAULT_SESSION_ID, get_session_store


app = FastAPI(
    title="BioQuant AI Assistant",
    description="Assistente especializado em Quantitative Biology com RAG, Gemini, entrada multimodal, avaliação e fallback via LM Studio.",
    version="2.4.0-lmstudio-fallback",
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

chatbot = DomainChatbotService()
evaluation_service = EvaluationService()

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

REPAIR_STEPS = [
    {
        "id": "extract_chunks",
        "name": "Processar PDFs em chunks",
        "script": SRC_DIR / "file_cleaner.py",
        "outputs": [DOCUMENTS_CHUNKS],
        "requires": [RAW_DIR],
        "timeout": 900,
    },
    {
        "id": "audit_chunks",
        "name": "Auditar chunks",
        "script": SRC_DIR / "chunk_quality_audit.py",
        "outputs": [AUDITED_CHUNKS, AUDIT_REPORT_JSON],
        "requires": [DOCUMENTS_CHUNKS],
        "timeout": 600,
    },
    {
        "id": "index_chromadb",
        "name": "Indexar ChromaDB",
        "script": SRC_DIR / "chromaDB_function.py",
        "outputs": [],
        "requires": [AUDITED_CHUNKS],
        "timeout": 1200,
    },
    {
        "id": "vector_analysis",
        "name": "Gerar análise vetorial",
        "script": SRC_DIR / "vector_analysis.py",
        "outputs": [VECTOR_JSONL, VECTOR_REPORT_JSON],
        "requires": [AUDITED_CHUNKS],
        "timeout": 1200,
    },
    {
        "id": "search_evaluation",
        "name": "Gerar avaliação de busca",
        "script": SRC_DIR / "search_evaluation.py",
        "outputs": [SEARCH_EVAL_REPORT_JSON],
        "requires": [AUDITED_CHUNKS],
        "timeout": 900,
    },
]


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


def _raw_files_info() -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    files = [p for p in RAW_DIR.iterdir() if p.suffix.lower() in {".pdf", ".txt", ".md"}]
    return {
        "exists": RAW_DIR.exists(),
        "path": str(RAW_DIR),
        "count": len(files),
        "files": [p.name for p in files[:30]],
    }


def _vector_database_info() -> dict:
    try:
        collection = abrir_collection()
        count = collection.count()
        return {
            "ok": count > 0,
            "count": count,
            "collection": getattr(collection, "name", "quantitative_biology_chunks"),
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "count": 0,
            "collection": "quantitative_biology_chunks",
            "error": str(exc),
        }


def _system_status_payload() -> dict:
    llm_status = chatbot.status()
    return {
        "storage_exists": STORAGE_DIR.exists(),
        "raw_files": _raw_files_info(),
        "documents_chunks": _file_info(DOCUMENTS_CHUNKS),
        "audited_chunks": _file_info(AUDITED_CHUNKS),
        "vector_analysis_chunks": _file_info(VECTOR_JSONL),
        "audit_report": _file_info(AUDIT_REPORT_JSON),
        "vector_report": _file_info(VECTOR_REPORT_JSON),
        "search_evaluation_report": _file_info(SEARCH_EVAL_REPORT_JSON),
        "search_eval_queries": _file_info(SEARCH_EVAL_QUERIES_JSON),
        "vector_database": _vector_database_info(),
        "llm": llm_status,
        "gemini": llm_status.get("gemini", llm_status),
        "lm_studio": llm_status.get("lm_studio", {}),
    }


def _path_ready(path: Path) -> bool:
    return path.exists() and (path.is_dir() or path.stat().st_size > 0)


def _step_outputs_ready(step: dict[str, Any]) -> bool:
    outputs = step.get("outputs", [])
    if not outputs:
        return False
    return all(_path_ready(Path(output)) for output in outputs)


def _step_requirements_ready(step: dict[str, Any]) -> tuple[bool, str | None]:
    for required in step.get("requires", []):
        required_path = Path(required)
        if required_path == RAW_DIR:
            raw = _raw_files_info()
            if raw["count"] <= 0:
                return False, "Nenhum PDF, TXT ou MD encontrado em data/raw."
        elif not _path_ready(required_path):
            return False, f"Arquivo obrigatório ausente: {required_path}"
    return True, None


def _needs_repair_step(step: dict[str, Any], status: dict[str, Any]) -> bool:
    if step["id"] == "index_chromadb":
        return not bool(status.get("vector_database", {}).get("ok"))
    return not _step_outputs_ready(step)


def _repair_env() -> dict[str, str]:
    env = os.environ.copy()
    current = env.get("PYTHONPATH", "")
    paths = [str(SRC_DIR), str(PROJECT_ROOT)]
    if current:
        paths.append(current)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _run_step(step: dict[str, Any]) -> dict[str, Any]:
    script = Path(step["script"])
    started = time.time()

    if not script.exists():
        return {
            "id": step["id"],
            "name": step["name"],
            "status": "failed",
            "detail": f"Script não encontrado: {script}",
            "duration_seconds": 0,
        }

    requirements_ok, requirements_detail = _step_requirements_ready(step)
    if not requirements_ok:
        return {
            "id": step["id"],
            "name": step["name"],
            "status": "skipped",
            "detail": requirements_detail,
            "duration_seconds": 0,
        }

    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(PROJECT_ROOT),
            env=_repair_env(),
            capture_output=True,
            text=True,
            timeout=int(step.get("timeout", 600)),
        )
        duration = round(time.time() - started, 2)
        output = "\n".join(part for part in [result.stdout.strip(), result.stderr.strip()] if part).strip()
        if len(output) > 6000:
            output = output[-6000:]

        return {
            "id": step["id"],
            "name": step["name"],
            "status": "completed" if result.returncode == 0 else "failed",
            "return_code": result.returncode,
            "detail": output or "Processo executado sem saída textual.",
            "duration_seconds": duration,
        }
    except subprocess.TimeoutExpired as exc:
        duration = round(time.time() - started, 2)
        output = "\n".join(part.decode("utf-8", errors="ignore") if isinstance(part, bytes) else str(part or "") for part in [exc.stdout, exc.stderr]).strip()
        return {
            "id": step["id"],
            "name": step["name"],
            "status": "failed",
            "detail": f"Tempo limite excedido. {output}".strip(),
            "duration_seconds": duration,
        }
    except Exception as exc:
        duration = round(time.time() - started, 2)
        return {
            "id": step["id"],
            "name": step["name"],
            "status": "failed",
            "detail": str(exc),
            "duration_seconds": duration,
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
        raise HTTPException(status_code=415, detail=f"Tipo de {label} não suportado: {mime_type}")

    data = await upload.read()
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Arquivo de {label} excede o limite de {max_bytes // (1024 * 1024)} MB.")

    return GeminiMedia(data=data, mime_type=mime_type, filename=upload.filename)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={"request": request})


@app.get("/api/health")
def health():
    llm_status = chatbot.status()
    return {
        "status": "ok",
        "project": "BioQuant AI Assistant",
        "domain": "Quantitative Biology",
        "generation_mode": "gemini_with_lm_studio_fallback",
        "gemini_configured": llm_status.get("gemini", {}).get("configured", False),
        "lm_studio_available": llm_status.get("lm_studio", {}).get("available", False),
        "llm_operational": llm_status.get("operational", False),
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
        "current_generation_mode": "Gemini API + RAG, com fallback local via LM Studio",
        "main_endpoint": "POST /api/chat",
        "multimodal_endpoint": "POST /api/chat/multimodal",
        "image_generation_endpoint": "POST /api/generate/image",
        "audio_generation_endpoint": "POST /api/generate/audio",
        "evaluation_endpoint": "POST /api/evaluate",
        "auto_repair_endpoint": "POST /api/system/repair",
        "chat_history_endpoint": "GET /api/chat/history",
        "swagger": "/docs",
        "llm": chatbot.status(),
    }


@app.get("/api/system/status")
def system_status():
    return _system_status_payload()


@app.post("/api/system/repair")
def repair_system():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    before = _system_status_payload()
    actions: list[dict[str, Any]] = []

    for step in REPAIR_STEPS:
        current_status = _system_status_payload()
        if not _needs_repair_step(step, current_status):
            actions.append({
                "id": step["id"],
                "name": step["name"],
                "status": "already_ok",
                "detail": "Etapa já estava pronta.",
                "duration_seconds": 0,
            })
            continue

        action = _run_step(step)
        actions.append(action)
        if action["status"] == "failed":
            break

    get_domain_collection.cache_clear()
    after = _system_status_payload()
    unresolved = []

    if not after.get("gemini", {}).get("configured"):
        unresolved.append("GEMINI_API_KEY não configurada no .env ou no ambiente do Docker.")
    if not after.get("vector_database", {}).get("ok"):
        unresolved.append(after.get("vector_database", {}).get("error") or "Base ChromaDB ainda não está pronta.")
    if after.get("raw_files", {}).get("count", 0) <= 0:
        unresolved.append("data/raw não possui documentos para indexar.")

    return {
        "ok": len(unresolved) == 0,
        "before": before,
        "after": after,
        "actions": actions,
        "unresolved": unresolved,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    return chatbot.generate_response(
        prompt=payload.prompt,
        top_k=payload.top_k,
        generate_image=payload.generate_image,
        generate_audio=payload.generate_audio,
        session_id=payload.session_id,
    )


@app.post("/api/chat/multimodal", response_model=ChatResponse)
async def chat_multimodal(
    prompt: str = Form(..., min_length=2, max_length=4000),
    top_k: int = Form(4, ge=1, le=8),
    generate_image: bool = Form(False),
    generate_audio: bool = Form(False),
    session_id: str = Form(DEFAULT_SESSION_ID),
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
):
    image_media = await _read_upload(image, allowed_mimes=ALLOWED_IMAGE_MIMES, max_bytes=MAX_IMAGE_BYTES, label="imagem")
    audio_media = await _read_upload(audio, allowed_mimes=ALLOWED_AUDIO_MIMES, max_bytes=MAX_AUDIO_BYTES, label="áudio")

    return chatbot.generate_response(
        prompt=prompt,
        top_k=top_k,
        image=image_media,
        audio=audio_media,
        generate_image=generate_image,
        generate_audio=generate_audio,
        session_id=session_id,
    )


@app.get("/api/chat/history")
def chat_history(session_id: str = Query(DEFAULT_SESSION_ID, max_length=80)):
    return get_session_store().snapshot(session_id)


@app.delete("/api/chat/history")
def clear_chat_history(session_id: str = Query(DEFAULT_SESSION_ID, max_length=80)):
    return get_session_store().clear(session_id)


@app.post("/api/evaluate", response_model=EvaluationResponse)
def evaluate_answer(payload: EvaluationRequest):
    return evaluation_service.evaluate(payload)


@app.post("/api/generate/image", response_model=ChatResponse)
def generate_image(payload: GenerateImageRequest):
    return chatbot.generate_image_only(payload.prompt)


@app.post("/api/generate/audio", response_model=ChatResponse)
def generate_audio(payload: GenerateAudioRequest):
    return chatbot.generate_audio_only(payload.text)


@app.get("/api/search")
def search_evidence(
    query: str = Query(..., min_length=2, description="Consulta semântica no domínio."),
    top_k: int = Query(5, ge=1, le=12),
):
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
    return {
        "quality_audit": _safe_json(AUDIT_REPORT_JSON),
        "vector_analysis": _safe_json(VECTOR_REPORT_JSON),
        "search_evaluation": _safe_json(SEARCH_EVAL_REPORT_JSON),
    }
