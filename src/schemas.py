from pydantic import BaseModel, Field
from typing import Literal


class ChatRequest(BaseModel):
    """Entrada principal da entrega parcial: prompt digitado no front-end."""

    prompt: str = Field(
        ...,
        min_length=2,
        max_length=1200,
        description="Pergunta do usuário sobre Quantitative Biology.",
        examples=["How can mathematical models help explain epidemic dynamics?"],
    )
    top_k: int = Field(
        4,
        ge=1,
        le=8,
        description="Quantidade de documentos/trechos recuperados para embasar a resposta.",
    )


class SourceItem(BaseModel):
    title: str
    doc_id: str | None = None
    chunk_index: int | str | None = None
    text_preview: str


class ChatResponse(BaseModel):
    answer: str
    domain: str = "Quantitative Biology"
    mode: Literal["partial_rag_mock", "out_of_domain", "knowledge_base_unavailable"]
    used_sources: bool
    sources: list[SourceItem] = []
    next_step: str | None = None
