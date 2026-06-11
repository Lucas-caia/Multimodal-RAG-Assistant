from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from gemini import GeminiConfigurationError, GeminiGeneratedMedia, GeminiMedia
from llm_service import LLMService, LLMServiceError
from semantic_search import abrir_collection, buscar_documentos_unicos
from session_store import DEFAULT_SESSION_ID, get_session_store

DOMAIN_NAME = "Quantitative Biology"

DOMAIN_TERMS = {
    "biology", "biological", "bio", "quantitative", "model", "models", "modeling", "modelling",
    "mathematical", "simulation", "cell", "cells", "gene", "genes", "genome", "genomic",
    "protein", "proteins", "mutation", "evolution", "population", "populations", "epidemic",
    "epidemiology", "infection", "infectious", "disease", "network", "systems", "organism",
    "organisms", "ecology", "leaf", "temperature", "water", "co2", "flux", "metabolism",
    "dna", "rna", "neural", "biophysics", "biostatistics", "biologia", "biológico",
    "biologica", "biológica", "genoma", "genes", "célula", "celula", "doença", "doenca",
    "epidemia", "população", "populacao", "ecologia", "proteína", "proteina",
}

OFF_DOMAIN_TERMS = {
    "football", "soccer", "futebol", "recipe", "receita", "movie", "filme", "stock",
    "bitcoin", "weather", "clima", "lottery", "loteria", "celebrity", "celebridade",
    "history of brazil", "política", "politica", "election", "eleição", "eleicao",
    "travel", "viagem", "hotel", "music", "música", "musica",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _sentences(text: str, limit: int = 2) -> str:
    text = _normalize(text)
    if not text:
        return ""

    pieces = re.split(r"(?<=[.!?])\s+", text)
    selected = " ".join(pieces[:limit]).strip()
    if len(selected) > 520:
        selected = selected[:520].rsplit(" ", 1)[0] + "..."
    return selected


def _has_domain_signal(prompt: str) -> bool:
    lower = prompt.lower()
    tokens = set(re.findall(r"[a-zA-ZÀ-ÿ0-9_+-]+", lower))
    if tokens & DOMAIN_TERMS:
        return True
    return any(term in lower for term in DOMAIN_TERMS if " " in term)


def _has_obvious_off_domain_signal(prompt: str) -> bool:
    lower = prompt.lower()
    return any(term in lower for term in OFF_DOMAIN_TERMS)


@lru_cache(maxsize=1)
def get_domain_collection():
    return abrir_collection()


class DomainChatbotService:
    """Serviço do chatbot: RAG + histórico + Gemini real com fallback LM Studio.

    O projeto usa uma conversa principal no front. O session_id serve apenas para manter
    o contexto entre turnos daquela conversa, sem implementar múltiplos chats ou login.
    """

    def generate_response(
        self,
        prompt: str,
        top_k: int = 4,
        image: GeminiMedia | None = None,
        audio: GeminiMedia | None = None,
        generate_image: bool = False,
        generate_audio: bool = False,
        session_id: str | None = DEFAULT_SESSION_ID,
    ) -> dict[str, Any]:
        clean_prompt = _normalize(prompt)
        session_store = get_session_store()
        resolved_session_id = session_store.normalize_session_id(session_id)

        if not clean_prompt:
            return self._error_response(
                "A pergunta está vazia.",
                mode="invalid_request",
                session_id=resolved_session_id,
            )

        sources: list[dict[str, Any]] = []
        context_blocks: list[str] = []
        rag_error: str | None = None
        conversation_history = session_store.get_history(resolved_session_id)

        should_try_rag = not (
            _has_obvious_off_domain_signal(clean_prompt) and not _has_domain_signal(clean_prompt)
        )

        if should_try_rag:
            try:
                collection = get_domain_collection()
                results = buscar_documentos_unicos(
                    collection=collection,
                    consulta=clean_prompt,
                    n_resultados_finais=top_k,
                    n_busca_inicial=max(20, top_k * 5),
                )
                sources = self._build_sources(results)
                context_blocks = self._build_context_blocks(sources)
            except Exception as exc:
                rag_error = str(exc)

        try:
            llm = LLMService()
            llm_result = llm.generate_answer(
                prompt=clean_prompt,
                context_blocks=context_blocks,
                conversation_history=conversation_history,
                image=image,
                audio=audio,
            )
            answer = llm_result.answer

            generated_image = None
            generated_audio = None

            if generate_image:
                generated_image = self._media_to_dict(llm.generate_image(prompt=clean_prompt))

            if generate_audio:
                audio_text = answer[:1800] if answer else clean_prompt
                generated_audio = self._media_to_dict(llm.generate_audio(text=audio_text))

            mode = f"{llm_result.provider_used}_rag" if sources else f"{llm_result.provider_used}_no_rag"
            if rag_error:
                mode = f"{llm_result.provider_used}_rag_unavailable"

            user_history_text = self._build_user_history_text(clean_prompt, image=image, audio=audio)
            session_store.append_turn(resolved_session_id, user_history_text, answer)
            history_count = len(session_store.get_history(resolved_session_id))

            return {
                "answer": answer,
                "domain": DOMAIN_NAME,
                "mode": mode,
                "used_sources": bool(sources),
                "sources": sources,
                "rag_error": rag_error,
                "generated_image": generated_image,
                "generated_audio": generated_audio,
                "next_step": None,
                "session_id": resolved_session_id,
                "history_count": history_count,
                "provider_used": llm_result.provider_used,
                "fallback_used": llm_result.fallback_used,
                "provider_error": llm_result.primary_error,
            }
        except GeminiConfigurationError as exc:
            return self._error_response(str(exc), mode="gemini_not_configured", session_id=resolved_session_id)
        except LLMServiceError as exc:
            return self._error_response(str(exc), mode="llm_error", session_id=resolved_session_id)
        except Exception as exc:
            return self._error_response(f"Erro ao chamar os provedores de IA: {exc}", mode="llm_error", session_id=resolved_session_id)

    def generate_image_only(self, prompt: str) -> dict[str, Any]:
        clean_prompt = _normalize(prompt)
        if not clean_prompt:
            return self._error_response("O prompt de imagem está vazio.", mode="invalid_request")
        try:
            media = LLMService().generate_image(prompt=clean_prompt)
            return {
                "answer": "Imagem gerada com sucesso pelo Gemini.",
                "domain": DOMAIN_NAME,
                "mode": "gemini_image",
                "used_sources": False,
                "sources": [],
                "generated_image": self._media_to_dict(media),
                "generated_audio": None,
                "rag_error": None,
                "next_step": None,
                "session_id": None,
                "history_count": 0,
                "provider_used": "gemini",
                "fallback_used": False,
                "provider_error": None,
            }
        except GeminiConfigurationError as exc:
            return self._error_response(str(exc), mode="gemini_not_configured")
        except Exception as exc:
            return self._error_response(f"Erro ao gerar imagem no Gemini: {exc}", mode="gemini_error")

    def generate_audio_only(self, text: str) -> dict[str, Any]:
        clean_text = _normalize(text)
        if not clean_text:
            return self._error_response("O texto para narração está vazio.", mode="invalid_request")
        try:
            media = LLMService().generate_audio(text=clean_text)
            return {
                "answer": "Áudio gerado com sucesso pelo Gemini.",
                "domain": DOMAIN_NAME,
                "mode": "gemini_audio",
                "used_sources": False,
                "sources": [],
                "generated_image": None,
                "generated_audio": self._media_to_dict(media),
                "rag_error": None,
                "next_step": None,
                "session_id": None,
                "history_count": 0,
                "provider_used": "gemini",
                "fallback_used": False,
                "provider_error": None,
            }
        except GeminiConfigurationError as exc:
            return self._error_response(str(exc), mode="gemini_not_configured")
        except Exception as exc:
            return self._error_response(f"Erro ao gerar áudio no Gemini: {exc}", mode="gemini_error")

    def status(self) -> dict[str, Any]:
        status = LLMService().status()
        status["chat_history"] = {
            "enabled": True,
            "max_messages": get_session_store().max_messages,
            "storage": "memory",
        }
        return status

    def _build_sources(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sources = []
        for item in results:
            text = str(item.get("text") or "")
            preview = _sentences(text, limit=2)
            sources.append(
                {
                    "title": str(item.get("title") or "Documento sem título"),
                    "doc_id": item.get("doc_id"),
                    "chunk_index": item.get("chunk_index"),
                    "text_preview": preview or text[:420],
                    "text": text,
                }
            )
        return sources

    def _build_context_blocks(self, sources: list[dict[str, Any]]) -> list[str]:
        blocks = []
        for idx, source in enumerate(sources, start=1):
            blocks.append(
                f"[Fonte {idx}]\n"
                f"Título: {source.get('title')}\n"
                f"Doc ID: {source.get('doc_id') or '-'} | Chunk: {source.get('chunk_index') or '-'}\n"
                f"Trecho: {source.get('text') or source.get('text_preview') or ''}"
            )
        return blocks

    @staticmethod
    def _build_user_history_text(
        prompt: str,
        *,
        image: GeminiMedia | None = None,
        audio: GeminiMedia | None = None,
    ) -> str:
        attachments = []
        if image is not None:
            attachments.append(f"imagem: {image.filename or image.mime_type}")
        if audio is not None:
            attachments.append(f"áudio: {audio.filename or audio.mime_type}")
        if attachments:
            return f"{prompt} [Anexos enviados: {', '.join(attachments)}]"
        return prompt

    @staticmethod
    def _media_to_dict(media: GeminiGeneratedMedia) -> dict[str, str | None]:
        return {
            "mime_type": media.mime_type,
            "data_base64": media.data_base64,
            "filename": media.filename,
            "description": media.description,
        }

    def _error_response(self, message: str, mode: str, session_id: str | None = None) -> dict[str, Any]:
        resolved_session_id = get_session_store().normalize_session_id(session_id)
        return {
            "answer": message,
            "domain": DOMAIN_NAME,
            "mode": mode,
            "used_sources": False,
            "sources": [],
            "rag_error": None,
            "generated_image": None,
            "generated_audio": None,
            "next_step": "Configure o Gemini e tente novamente." if "gemini" in mode else None,
            "session_id": resolved_session_id,
            "history_count": len(get_session_store().get_history(resolved_session_id)),
            "provider_used": None,
            "fallback_used": False,
            "provider_error": message,
        }
