from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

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


class DomainChatbotService:
    """
    Serviço usado na entrega parcial.

    Ele reaproveita a busca semântica existente com ChromaDB e monta uma resposta
    explicativa simples a partir dos trechos recuperados. A integração generativa
    real com Gemini fica para o próximo marco do projeto.
    """

    def generate_response(self, prompt: str, top_k: int = 4) -> dict[str, Any]:
        clean_prompt = _normalize(prompt)

        if not clean_prompt:
            return self._out_of_domain_response("A pergunta está vazia.")

        if _has_obvious_off_domain_signal(clean_prompt) and not _has_domain_signal(clean_prompt):
            return self._out_of_domain_response(
                "A pergunta parece estar fora do domínio de Quantitative Biology."
            )

        try:
            collection = get_domain_collection()
            results = buscar_documentos_unicos(
                collection=collection,
                consulta=clean_prompt,
                n_resultados_finais=top_k,
                n_busca_inicial=max(20, top_k * 5),
            )
        except Exception as exc:  # Fail soft para a demonstração não quebrar.
            return self._knowledge_base_unavailable_response(clean_prompt, error=str(exc))

        if not results:
            return self._out_of_domain_response(
                "Não encontrei trechos relevantes na base de conhecimento atual."
            )

        return self._build_partial_answer(clean_prompt, results)

    def _build_partial_answer(self, prompt: str, results: list[dict[str, Any]]) -> dict[str, Any]:
        sources = []
        evidence_lines = []

        for idx, item in enumerate(results, start=1):
            title = str(item.get("title") or "Documento sem título")
            doc_id = item.get("doc_id")
            chunk_index = item.get("chunk_index")
            text = str(item.get("text") or "")
            preview = _sentences(text, limit=2)

            if preview:
                evidence_lines.append(f"{idx}. {preview}")

            sources.append(
                {
                    "title": title,
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "text_preview": preview or text[:420],
                }
            )

        if evidence_lines:
            evidence = "\n".join(evidence_lines[:3])
        else:
            evidence = "A busca encontrou documentos do domínio, mas os trechos recuperados precisam ser revisados."

        answer = (
            "Esta é uma resposta parcial baseada na base de conhecimento de Quantitative Biology.\n\n"
            f"Pergunta interpretada: {prompt}\n\n"
            "O sistema recuperou trechos relacionados ao tema e, nesta entrega parcial, "
            "monta uma resposta explicativa usando essas evidências. Em termos gerais, "
            "o assunto deve ser tratado como um problema biológico analisado com apoio "
            "de modelos, dados, simulações ou métodos quantitativos.\n\n"
            "Evidências recuperadas:\n"
            f"{evidence}\n\n"
            "Na versão final, estes mesmos trechos serão enviados ao modelo generativo "
            "via API, por exemplo Google Gemini, para gerar uma resposta mais natural, "
            "com melhor síntese e mantendo a limitação ao domínio."
        )

        return {
            "answer": answer,
            "domain": DOMAIN_NAME,
            "mode": "partial_rag_mock",
            "used_sources": True,
            "sources": sources,
            "next_step": "Integrar Gemini para transformar os trechos recuperados em resposta generativa final.",
        }

    def _out_of_domain_response(self, reason: str) -> dict[str, Any]:
        return {
            "answer": (
                "Não consigo responder essa pergunta com segurança porque ela está fora "
                "do domínio configurado para este assistente. Este protótipo foi limitado "
                "a Quantitative Biology e deve responder apenas com base nos documentos "
                "da base de conhecimento.\n\n"
                f"Motivo: {reason}"
            ),
            "domain": DOMAIN_NAME,
            "mode": "out_of_domain",
            "used_sources": False,
            "sources": [],
            "next_step": "Reformule a pergunta usando um tema de biologia quantitativa, modelagem, epidemias, genética, ecologia ou sistemas biológicos.",
        }

    def _knowledge_base_unavailable_response(self, prompt: str, error: str | None = None) -> dict[str, Any]:
        detail = f" Detalhe técnico: {error}" if error else ""
        return {
            "answer": (
                "A interface e a API estão funcionando, mas a base vetorial ainda não foi "
                "carregada neste ambiente. Para a entrega parcial, isto ainda demonstra o "
                "fluxo prompt -> API -> resposta. Quando o ChromaDB estiver disponível, "
                "a resposta será montada com trechos reais dos PDFs do domínio.\n\n"
                f"Pergunta recebida: {prompt}.{detail}"
            ),
            "domain": DOMAIN_NAME,
            "mode": "knowledge_base_unavailable",
            "used_sources": False,
            "sources": [],
            "next_step": "Rodar o pipeline de ingestão ou manter a pasta storage/ gerada localmente.",
        }
