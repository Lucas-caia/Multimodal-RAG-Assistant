from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from gemini import DOMAIN_NAME, GeminiConfigurationError, SYSTEM_RULES
from llm_service import get_gemini_service
from schemas import EvaluationMetric, EvaluationRequest, EvaluationResponse

EVALUATION_SYSTEM = f"""
Você é um avaliador técnico de respostas de um assistente acadêmico de {DOMAIN_NAME}.
Sua função é avaliar qualidade, fidelidade ao contexto e segurança acadêmica.
Não responda a pergunta do usuário; apenas avalie a resposta fornecida.
Retorne somente JSON válido, sem markdown.
""".strip()

METRIC_KEYS = [
    "faithfulness",
    "answer_relevancy",
    "domain_adherence",
    "scientific_clarity",
    "math_consistency",
    "source_usage",
]


@dataclass
class ParsedMetric:
    score: float
    comment: str = ""


class EvaluationService:
    """Avaliação automática com Gemini LLM-as-Judge e fallback heurístico."""

    def evaluate(self, payload: EvaluationRequest) -> EvaluationResponse:
        try:
            raw = self._call_gemini_judge(payload)
            parsed = self._parse_judge_json(raw)
            metrics = self._metrics_from_parsed(parsed)
            final_score = self._final_score(metrics)
            return EvaluationResponse(
                domain=payload.domain,
                evaluator="gemini_llm_judge",
                metrics={key: EvaluationMetric(score=value.score, comment=value.comment) for key, value in metrics.items()},
                final_score=final_score,
                passed=final_score >= 0.75,
                justification=str(parsed.get("justification") or parsed.get("justificativa") or "Avaliação concluída pelo Gemini."),
                raw_judge_response=raw,
                warnings=[],
                metadata={"metric_keys": METRIC_KEYS},
            )
        except Exception as exc:
            metrics, justification = self._heuristic_metrics(payload)
            final_score = self._final_score(metrics)
            return EvaluationResponse(
                domain=payload.domain,
                evaluator="heuristic_fallback",
                metrics={key: EvaluationMetric(score=value.score, comment=value.comment) for key, value in metrics.items()},
                final_score=final_score,
                passed=final_score >= 0.65,
                justification=justification,
                raw_judge_response=None,
                warnings=[f"Gemini Judge indisponível ou retornou JSON inválido: {exc}"],
                metadata={"metric_keys": METRIC_KEYS},
            )

    def _call_gemini_judge(self, payload: EvaluationRequest) -> str:
        contexts_text = self._format_contexts(payload.contexts)
        judge_prompt = f"""
Avalie a resposta de um assistente especializado em {payload.domain}.

Pergunta do usuário:
{payload.question}

Resposta gerada:
{payload.answer}

Contextos recuperados pelo RAG:
{contexts_text}

Critérios, todos de 0.0 a 1.0:
1. faithfulness: a resposta está fundamentada nos contextos quando eles existem?
2. answer_relevancy: a resposta atende exatamente à pergunta?
3. domain_adherence: a resposta permanece no domínio de {payload.domain}?
4. scientific_clarity: a explicação é clara, acadêmica e compreensível?
5. math_consistency: fórmulas, relações quantitativas e lógica matemática fazem sentido?
6. source_usage: a resposta usa ou reconhece adequadamente as fontes/contextos?

Regras:
- Penalize invenção de fonte ou afirmações não sustentadas.
- Se não houver contexto, faithfulness e source_usage devem avaliar transparência sobre essa ausência.
- Penalize respostas fora do domínio.
- Retorne somente JSON válido.

Formato obrigatório:
{{
  "faithfulness": {{"score": 0.0, "comment": "..."}},
  "answer_relevancy": {{"score": 0.0, "comment": "..."}},
  "domain_adherence": {{"score": 0.0, "comment": "..."}},
  "scientific_clarity": {{"score": 0.0, "comment": "..."}},
  "math_consistency": {{"score": 0.0, "comment": "..."}},
  "source_usage": {{"score": 0.0, "comment": "..."}},
  "justification": "síntese curta da avaliação"
}}
""".strip()
        raw = get_gemini_service().generate_text(
            prompt=judge_prompt,
            system_instruction=EVALUATION_SYSTEM,
            max_output_tokens=1200,
            temperature=0.1,
            response_mime_type="application/json",
        )
        if not raw:
            raise RuntimeError("Gemini Judge retornou resposta vazia.")
        return raw

    @staticmethod
    def _format_contexts(contexts: list[str]) -> str:
        if not contexts:
            return "Nenhum contexto foi informado."
        blocks = []
        for idx, context in enumerate(contexts[:8], start=1):
            text = re.sub(r"\s+", " ", context or "").strip()
            blocks.append(f"[Contexto {idx}] {text[:1800]}")
        return "\n\n".join(blocks)

    @staticmethod
    def _parse_judge_json(raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
            text = re.sub(r"```$", "", text).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                raise
            return json.loads(match.group(0))

    @staticmethod
    def _normalize_score(value: Any) -> float:
        try:
            score = float(value)
        except Exception:
            return 0.0
        if score > 1.0:
            score = score / 5.0 if score <= 5.0 else score / 100.0
        return max(0.0, min(1.0, score))

    def _metrics_from_parsed(self, parsed: dict[str, Any]) -> dict[str, ParsedMetric]:
        metrics: dict[str, ParsedMetric] = {}
        for key in METRIC_KEYS:
            value = parsed.get(key, {})
            if isinstance(value, dict):
                score = self._normalize_score(value.get("score", value.get("nota", 0)))
                comment = str(value.get("comment") or value.get("comentario") or "")
            else:
                score = self._normalize_score(value)
                comment = ""
            metrics[key] = ParsedMetric(score=score, comment=comment)
        return metrics

    @staticmethod
    def _final_score(metrics: dict[str, ParsedMetric]) -> float:
        weights = {
            "faithfulness": 0.22,
            "answer_relevancy": 0.20,
            "domain_adherence": 0.18,
            "scientific_clarity": 0.15,
            "math_consistency": 0.15,
            "source_usage": 0.10,
        }
        score = sum(metrics[key].score * weights[key] for key in METRIC_KEYS)
        return round(max(0.0, min(1.0, score)), 3)

    def _heuristic_metrics(self, payload: EvaluationRequest) -> tuple[dict[str, ParsedMetric], str]:
        q_terms = self._important_terms(payload.question)
        a_terms = self._important_terms(payload.answer)
        overlap = len(q_terms & a_terms) / max(1, len(q_terms))

        has_context = bool(payload.contexts)
        context_text = " ".join(payload.contexts).lower()
        answer_lower = payload.answer.lower()
        context_terms = self._important_terms(context_text) if context_text else set()
        context_overlap = len(context_terms & a_terms) / max(1, min(len(context_terms), 25)) if context_terms else 0.0

        domain_terms = {
            "biology", "biologia", "quantitative", "quantitativa", "model", "modelo", "population",
            "população", "populacao", "equation", "equação", "equacao", "dynamic", "dinâmica",
            "dinamica", "gene", "genética", "genetica", "ecology", "ecologia", "enzyme", "enzima",
            "epidemic", "epidemia", "network", "rede", "statistical", "estatística", "estatistica",
        }
        domain_score = 0.95 if (a_terms & domain_terms or q_terms & domain_terms) else 0.55
        clarity_score = 0.85 if 120 <= len(payload.answer) <= 5000 else 0.65
        math_score = 0.8 if any(token in answer_lower for token in ["modelo", "equação", "equation", "taxa", "variável", "variable", "parâmetro", "parameter", "\u03bb", "dx", "dt"]) else 0.65
        faithfulness_score = 0.75 if not has_context else min(0.95, 0.45 + context_overlap)
        source_score = 0.7 if not has_context else (0.9 if ("[fonte" in answer_lower or context_overlap > 0.25) else 0.55)

        metrics = {
            "faithfulness": ParsedMetric(round(faithfulness_score, 3), "Estimativa heurística por sobreposição com contexto."),
            "answer_relevancy": ParsedMetric(round(max(0.35, min(0.95, overlap)), 3), "Estimativa heurística por sobreposição entre pergunta e resposta."),
            "domain_adherence": ParsedMetric(round(domain_score, 3), "Estimativa heurística por termos do domínio."),
            "scientific_clarity": ParsedMetric(round(clarity_score, 3), "Estimativa heurística por tamanho e estrutura da resposta."),
            "math_consistency": ParsedMetric(round(math_score, 3), "Estimativa heurística; não substitui validação matemática humana."),
            "source_usage": ParsedMetric(round(source_score, 3), "Estimativa heurística de uso de contexto/fonte."),
        }
        return metrics, "Avaliação heurística usada porque o Gemini Judge não pôde ser executado."

    @staticmethod
    def _important_terms(text: str) -> set[str]:
        stopwords = {
            "para", "com", "uma", "que", "por", "dos", "das", "the", "and", "with", "from", "this", "that",
            "como", "qual", "quais", "sobre", "explique", "resposta", "pergunta", "mais", "less", "than",
        }
        tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9_+-]{4,}", (text or "").lower())
        return {token for token in tokens if token not in stopwords}
