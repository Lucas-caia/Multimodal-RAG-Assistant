from schemas import EvaluationRequest
from evaluation_service import EvaluationService


class FakeGeminiJudge:
    def generate_text(self, **kwargs):
        return """
        {
          "faithfulness": {"score": 0.9, "comment": "usa o contexto"},
          "answer_relevancy": {"score": 0.85, "comment": "responde à pergunta"},
          "domain_adherence": {"score": 1.0, "comment": "dentro do domínio"},
          "scientific_clarity": {"score": 0.8, "comment": "clara"},
          "math_consistency": {"score": 0.75, "comment": "consistente"},
          "source_usage": {"score": 0.8, "comment": "cita fonte"},
          "justification": "boa resposta"
        }
        """


def test_evaluation_service_uses_gemini_judge(monkeypatch):
    monkeypatch.setattr("evaluation_service.get_gemini_service", lambda: FakeGeminiJudge())

    payload = EvaluationRequest(
        question="Explique crescimento logístico.",
        answer="O crescimento logístico modela uma população com capacidade de suporte K.",
        contexts=["O modelo logístico inclui taxa de crescimento e capacidade de suporte."],
    )

    result = EvaluationService().evaluate(payload)

    assert result.evaluator == "gemini_llm_judge"
    assert result.final_score > 0.8
    assert result.metrics["domain_adherence"].score == 1.0
    assert result.passed is True


def test_evaluation_service_falls_back_to_heuristic(monkeypatch):
    def broken_judge():
        raise RuntimeError("sem chave")

    monkeypatch.setattr("evaluation_service.get_gemini_service", broken_judge)

    payload = EvaluationRequest(
        question="Explique um modelo de população em biologia quantitativa.",
        answer="Um modelo de população usa equação, taxa de crescimento e parâmetro para representar dinâmica biológica.",
        contexts=[],
    )

    result = EvaluationService().evaluate(payload)

    assert result.evaluator == "heuristic_fallback"
    assert result.final_score >= 0
    assert result.warnings
