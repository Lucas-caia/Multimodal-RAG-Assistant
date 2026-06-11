from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from gemini import GeminiConfigurationError, GeminiMedia, GeminiService
from lmstudio import LMStudioError, LMStudioService


@dataclass
class LLMResult:
    answer: str
    provider_used: str
    fallback_used: bool
    primary_error: str | None = None


class LLMServiceError(RuntimeError):
    """Erro quando nenhum provedor conseguiu responder."""


@lru_cache(maxsize=1)
def get_gemini_service() -> GeminiService:
    return GeminiService()


@lru_cache(maxsize=1)
def get_lmstudio_service() -> LMStudioService:
    return LMStudioService()


class LLMService:
    """Orquestra Gemini como principal e LM Studio como fallback local."""

    def generate_answer(
        self,
        *,
        prompt: str,
        context_blocks: list[str] | None = None,
        conversation_history: list[dict[str, Any]] | None = None,
        image: GeminiMedia | None = None,
        audio: GeminiMedia | None = None,
    ) -> LLMResult:
        primary_error: str | None = None

        try:
            answer = get_gemini_service().answer_with_context(
                prompt=prompt,
                context_blocks=context_blocks or [],
                conversation_history=conversation_history or [],
                image=image,
                audio=audio,
            )
            return LLMResult(
                answer=answer,
                provider_used="gemini",
                fallback_used=False,
                primary_error=None,
            )
        except GeminiConfigurationError as exc:
            primary_error = str(exc)
        except Exception as exc:
            primary_error = f"Gemini falhou: {exc}"

        try:
            answer = get_lmstudio_service().answer_with_context(
                prompt=prompt,
                context_blocks=context_blocks or [],
                conversation_history=conversation_history or [],
                image=image,
                audio=audio,
            )
            return LLMResult(
                answer=answer,
                provider_used="lm_studio",
                fallback_used=True,
                primary_error=primary_error,
            )
        except LMStudioError as exc:
            fallback_error = str(exc)
        except Exception as exc:
            fallback_error = f"LM Studio falhou: {exc}"

        raise LLMServiceError(
            "Nenhum provedor de LLM conseguiu responder. "
            f"Erro Gemini: {primary_error or 'indisponível'}. "
            f"Erro LM Studio: {fallback_error}."
        )

    def generate_image(self, *, prompt: str):
        return get_gemini_service().generate_image(prompt=prompt)

    def generate_audio(self, *, text: str):
        return get_gemini_service().generate_audio(text=text)

    def status(self) -> dict[str, Any]:
        try:
            gemini_status = get_gemini_service().build_status()
        except Exception as exc:
            gemini_status = {
                "configured": False,
                "error": str(exc),
            }

        try:
            lmstudio_status = get_lmstudio_service().status()
        except Exception as exc:
            lmstudio_status = {
                "enabled": False,
                "available": False,
                "error": str(exc),
            }

        return {
            "primary": "gemini",
            "fallback": "lm_studio",
            "gemini": gemini_status,
            "lm_studio": lmstudio_status,
            "operational": bool(gemini_status.get("configured")) or bool(lmstudio_status.get("available")),
        }
