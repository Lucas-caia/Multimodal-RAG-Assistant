from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from typing import Any

import httpx

from gemini import GeminiMedia, SYSTEM_RULES


class LMStudioError(RuntimeError):
    """Erro controlado do fallback local via LM Studio."""


@dataclass
class LMStudioStatus:
    enabled: bool
    available: bool
    base_url: str
    model: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "available": self.available,
            "base_url": self.base_url,
            "model": self.model,
            "error": self.error,
        }


class LMStudioService:
    """Fallback local usando o servidor OpenAI-compatible do LM Studio.

    Configure o LM Studio para iniciar o servidor local e coloque a URL no .env.
    Exemplo no host usando Docker: LM_STUDIO_BASE_URL=http://host.docker.internal:1234/v1
    """

    def __init__(self) -> None:
        self.enabled = os.getenv("LM_STUDIO_ENABLED", "true").lower() not in {"0", "false", "no", "off"}
        self.base_url = self._normalize_base_url(os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"))
        self.model = (os.getenv("LM_STUDIO_MODEL") or "").strip() or None
        self.api_key = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
        self.timeout_seconds = float(os.getenv("LM_STUDIO_TIMEOUT_SECONDS", "90"))

    def answer_with_context(
        self,
        *,
        prompt: str,
        context_blocks: list[str] | None = None,
        conversation_history: list[dict[str, Any]] | None = None,
        image: GeminiMedia | None = None,
        audio: GeminiMedia | None = None,
    ) -> str:
        if not self.enabled:
            raise LMStudioError("Fallback LM Studio está desativado por LM_STUDIO_ENABLED=false.")

        model = self.model or self._resolve_model()
        if not model:
            raise LMStudioError("Nenhum modelo carregado no LM Studio. Inicie um modelo e o servidor local.")

        messages = [
            {
                "role": "system",
                "content": (
                    f"{SYSTEM_RULES}\n\n"
                    "Você está rodando como fallback local via LM Studio porque o Gemini falhou. "
                    "Responda de forma objetiva e informe limitações de mídia quando necessário."
                ),
            },
            {
                "role": "user",
                "content": self._build_user_content(
                    prompt=prompt,
                    context_blocks=context_blocks or [],
                    conversation_history=conversation_history or [],
                    image=image,
                    audio=audio,
                ),
            },
        ]

        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.25,
            "top_p": 0.9,
            "stream": False,
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:700] if exc.response is not None else str(exc)
            raise LMStudioError(f"LM Studio retornou erro HTTP: {detail}") from exc
        except Exception as exc:
            raise LMStudioError(f"Não foi possível chamar o LM Studio em {self.base_url}: {exc}") from exc

        try:
            answer = str(data["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:
            raise LMStudioError(f"Resposta inesperada do LM Studio: {data}") from exc

        if not answer:
            raise LMStudioError("LM Studio retornou resposta vazia.")
        return answer

    def status(self) -> dict[str, Any]:
        if not self.enabled:
            return LMStudioStatus(
                enabled=False,
                available=False,
                base_url=self.base_url,
                model=self.model,
                error="Desativado por configuração.",
            ).to_dict()

        try:
            with httpx.Client(timeout=3.0) as client:
                response = client.get(f"{self.base_url}/models", headers=self._headers())
                response.raise_for_status()
                data = response.json()

            model_ids = [str(item.get("id", "")) for item in data.get("data", [])]
            selected_model = self.model or (model_ids[0] if model_ids else None)

            if self.model and model_ids and self.model not in model_ids:
                return LMStudioStatus(
                    enabled=True,
                    available=True,
                    base_url=self.base_url,
                    model=self.model,
                    error=f"Servidor ativo, mas o modelo configurado não apareceu em /models. Modelos: {', '.join(model_ids[:5])}",
                ).to_dict()

            return LMStudioStatus(
                enabled=True,
                available=bool(selected_model),
                base_url=self.base_url,
                model=selected_model,
                error=None if selected_model else "Servidor ativo, mas nenhum modelo carregado foi encontrado.",
            ).to_dict()
        except Exception as exc:
            return LMStudioStatus(
                enabled=True,
                available=False,
                base_url=self.base_url,
                model=self.model,
                error=str(exc),
            ).to_dict()

    def _resolve_model(self) -> str | None:
        try:
            with httpx.Client(timeout=3.0) as client:
                response = client.get(f"{self.base_url}/models", headers=self._headers())
                response.raise_for_status()
                data = response.json()
            models = data.get("data", [])
            if models:
                return str(models[0].get("id") or "").strip() or None
        except Exception:
            return None
        return None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        normalized = (base_url or "http://localhost:1234/v1").rstrip("/")
        if normalized.endswith("/chat/completions"):
            normalized = normalized[: -len("/chat/completions")]
        if not normalized.endswith("/v1"):
            normalized = f"{normalized}/v1"
        return normalized

    @staticmethod
    def _build_user_content(
        *,
        prompt: str,
        context_blocks: list[str],
        conversation_history: list[dict[str, Any]],
        image: GeminiMedia | None,
        audio: GeminiMedia | None,
    ) -> str | list[dict[str, Any]]:
        context_text = "\n\n".join(context_blocks) if context_blocks else "Nenhum contexto RAG foi recuperado."

        history_lines = []
        for message in conversation_history[-10:]:
            role = "Usuário" if message.get("role") == "user" else "Assistente"
            content = str(message.get("content") or "").strip()
            if content:
                history_lines.append(f"{role}: {content}")
        history_text = "\n".join(history_lines) if history_lines else "Sem histórico anterior."

        media_note = ""
        if audio is not None:
            media_note = (
                "\nObservação: há áudio anexado, mas o fallback LM Studio deste projeto não "
                "faz transcrição de áudio. Informe essa limitação se o áudio for essencial."
            )

        text = f"""
Histórico recente:
{history_text}

Contexto recuperado do RAG:
{context_text}

Pergunta atual:
{prompt}{media_note}
""".strip()

        if image is None:
            return text

        image_base64 = base64.b64encode(image.data).decode("utf-8")
        return [
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image.mime_type};base64,{image_base64}",
                },
            },
        ]
