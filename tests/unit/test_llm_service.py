import pytest

from llm_service import LLMService, LLMServiceError


class BrokenGemini:
    def answer_with_context(self, **kwargs):
        raise RuntimeError("Gemini indisponível")


class WorkingLMStudio:
    def answer_with_context(self, **kwargs):
        return "Resposta via LM Studio fallback."


class BrokenLMStudio:
    def answer_with_context(self, **kwargs):
        raise RuntimeError("LM Studio indisponível")


def test_llm_service_uses_lm_studio_when_gemini_fails(monkeypatch):
    monkeypatch.setattr("llm_service.get_gemini_service", lambda: BrokenGemini())
    monkeypatch.setattr("llm_service.get_lmstudio_service", lambda: WorkingLMStudio())

    result = LLMService().generate_answer(prompt="Explique dinâmica populacional.")

    assert result.provider_used == "lm_studio"
    assert result.fallback_used is True
    assert "Gemini" in result.primary_error
    assert "LM Studio" in result.answer


def test_llm_service_raises_when_all_providers_fail(monkeypatch):
    monkeypatch.setattr("llm_service.get_gemini_service", lambda: BrokenGemini())
    monkeypatch.setattr("llm_service.get_lmstudio_service", lambda: BrokenLMStudio())

    with pytest.raises(LLMServiceError) as exc_info:
        LLMService().generate_answer(prompt="Explique dinâmica populacional.")

    message = str(exc_info.value)
    assert "Gemini" in message
    assert "LM Studio" in message