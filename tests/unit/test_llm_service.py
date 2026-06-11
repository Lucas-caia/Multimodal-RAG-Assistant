import pytest

from llm_service import LLMService, LLMServiceError


class BrokenGemini:
    def answer_with_context(self, **kwargs):
        raise RuntimeError("Gemini indisponível")


class WorkingOllama:
    def answer_with_context(self, **kwargs):
        return "Resposta via Ollama fallback."


class BrokenOllama:
    def answer_with_context(self, **kwargs):
        raise RuntimeError("Ollama indisponível")


def test_llm_service_uses_ollama_when_gemini_fails(monkeypatch):
    monkeypatch.setattr("llm_service.get_gemini_service", lambda: BrokenGemini())
    monkeypatch.setattr("llm_service.get_ollama_service", lambda: WorkingOllama())

    result = LLMService().generate_answer(prompt="Explique dinâmica populacional.")

    assert result.provider_used == "ollama"
    assert result.fallback_used is True
    assert "Gemini" in result.primary_error
    assert "Ollama" in result.answer


def test_llm_service_raises_when_all_providers_fail(monkeypatch):
    monkeypatch.setattr("llm_service.get_gemini_service", lambda: BrokenGemini())
    monkeypatch.setattr("llm_service.get_ollama_service", lambda: BrokenOllama())

    with pytest.raises(LLMServiceError):
        LLMService().generate_answer(prompt="Explique dinâmica populacional.")
