from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Entrada textual do chatbot. Para imagem/áudio, use /api/chat/multimodal."""

    prompt: str = Field(
        ...,
        min_length=2,
        max_length=4000,
        description="Pergunta do usuário sobre Quantitative Biology.",
        examples=["How can mathematical models help explain epidemic dynamics?"],
    )
    top_k: int = Field(
        4,
        ge=1,
        le=8,
        description="Quantidade de documentos/trechos recuperados para embasar a resposta.",
    )
    generate_image: bool = Field(
        False,
        description="Quando true, também solicita uma imagem educacional ao Gemini.",
    )
    generate_audio: bool = Field(
        False,
        description="Quando true, também solicita uma narração em áudio da resposta ao Gemini.",
    )
    session_id: str | None = Field(
        "main",
        max_length=80,
        description="Identificador da conversa atual. O front usa apenas uma conversa principal.",
    )


class GenerateImageRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=2000)


class GenerateAudioRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=3000)


class SourceItem(BaseModel):
    title: str
    doc_id: str | None = None
    chunk_index: int | str | None = None
    text_preview: str


class GeneratedMedia(BaseModel):
    mime_type: str
    data_base64: str
    filename: str
    description: str | None = None


class ChatResponse(BaseModel):
    answer: str
    domain: str = "Quantitative Biology"
    mode: Literal[
        "gemini_rag",
        "gemini_no_rag",
        "gemini_rag_unavailable",
        "lm_studio_rag",
        "lm_studio_no_rag",
        "lm_studio_rag_unavailable",
        "gemini_image",
        "gemini_audio",
        "gemini_not_configured",
        "gemini_error",
        "lm_studio_error",
        "llm_error",
        "invalid_request",
    ]
    used_sources: bool
    sources: list[SourceItem] = Field(default_factory=list)
    rag_error: str | None = None
    generated_image: GeneratedMedia | None = None
    generated_audio: GeneratedMedia | None = None
    next_step: str | None = None
    session_id: str | None = None
    history_count: int = 0
    provider_used: str | None = Field(
        None,
        description="Provedor que gerou a resposta textual: gemini ou lm_studio.",
    )
    fallback_used: bool = Field(
        False,
        description="True quando Gemini falhou e o sistema respondeu via fallback LM Studio.",
    )
    provider_error: str | None = Field(
        None,
        description="Erro do provedor principal quando fallback foi usado, ou erro consolidado.",
    )


class EvaluationRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    answer: str = Field(..., min_length=2, max_length=8000)
    contexts: list[str] = Field(
        default_factory=list,
        description="Trechos recuperados pelo RAG usados como contexto da resposta.",
    )
    domain: str = Field("Quantitative Biology", max_length=120)


class EvaluationMetric(BaseModel):
    score: float = Field(..., ge=0, le=1)
    comment: str = ""


class EvaluationResponse(BaseModel):
    domain: str = "Quantitative Biology"
    evaluator: Literal["gemini_llm_judge", "heuristic_fallback"]
    metrics: dict[str, EvaluationMetric]
    final_score: float = Field(..., ge=0, le=1)
    passed: bool
    justification: str
    raw_judge_response: str | None = None
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
