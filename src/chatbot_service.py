from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from gemini import GeminiConfigurationError, GeminiGeneratedMedia, GeminiMedia, GeminiService
from semantic_search import abrir_collection, buscar_documentos_unicos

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


@lru_cache(maxsize=1)
def get_gemini_service() -> GeminiService:
    return GeminiService()


class DomainChatbotService:
    """Serviço do chatbot: RAG + Gemini real.

    A resposta deixou de ser placeholder. Para perguntas válidas, o serviço tenta recuperar
    contexto no ChromaDB e sempre chama Gemini para a síntese final. Se o ChromaDB estiver
    vazio/indisponível, o Gemini ainda responde, mas o modo indica que não houve RAG.
    """

    def generate_response(
        self,
        prompt: str,
        top_k: int = 4,
        image: GeminiMedia | None = None,
        audio: GeminiMedia | None = None,
        generate_image: bool = False,
        generate_audio: bool = False,
    ) -> dict[str, Any]:
        clean_prompt = _normalize(prompt)

        if not clean_prompt:
            return self._error_response("A pergunta está vazia.", mode="invalid_request")

        sources: list[dict[str, Any]] = []
        context_blocks: list[str] = []
        rag_error: str | None = None

        # Ainda mantemos uma verificação leve só para evitar busca semântica inútil.
        # A decisão final de recusar fora do domínio também está no SYSTEM_RULES do Gemini.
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
            gemini = get_gemini_service()
            answer = gemini.answer_with_context(
                prompt=clean_prompt,
                context_blocks=context_blocks,
                image=image,
                audio=audio,
            )

            generated_image = None
            generated_audio = None

            if generate_image:
                generated_image = self._media_to_dict(gemini.generate_image(prompt=clean_prompt))

            if generate_audio:
                audio_text = answer[:1800] if answer else clean_prompt
                generated_audio = self._media_to_dict(gemini.generate_audio(text=audio_text))

            mode = "gemini_rag" if sources else "gemini_no_rag"
            if rag_error:
                mode = "gemini_rag_unavailable"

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
            }
        except GeminiConfigurationError as exc:
            return self._error_response(str(exc), mode="gemini_not_configured")
        except Exception as exc:
            return self._error_response(f"Erro ao chamar Gemini: {exc}", mode="gemini_error")

    def generate_image_only(self, prompt: str) -> dict[str, Any]:
        clean_prompt = _normalize(prompt)
        if not clean_prompt:
            return self._error_response("O prompt de imagem está vazio.", mode="invalid_request")
        try:
            media = get_gemini_service().generate_image(prompt=clean_prompt)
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
            media = get_gemini_service().generate_audio(text=clean_text)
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
            }
        except GeminiConfigurationError as exc:
            return self._error_response(str(exc), mode="gemini_not_configured")
        except Exception as exc:
            return self._error_response(f"Erro ao gerar áudio no Gemini: {exc}", mode="gemini_error")

    def status(self) -> dict[str, Any]:
        try:
            return get_gemini_service().build_status()
        except Exception as exc:
            return {"configured": False, "error": str(exc)}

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
    def _media_to_dict(media: GeminiGeneratedMedia) -> dict[str, str | None]:
        return {
            "mime_type": media.mime_type,
            "data_base64": media.data_base64,
            "filename": media.filename,
            "description": media.description,
        }

    def _error_response(self, message: str, mode: str) -> dict[str, Any]:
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
        }
