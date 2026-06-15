from fastapi.testclient import TestClient

import chatbot_service
from app import app
from llm_service import LLMResult


class FakeLLMService:
    def generate_answer(self, **kwargs):
        return LLMResult(
            answer="Resposta gerada pelo fallback local via LM Studio.",
            provider_used="lm_studio",
            fallback_used=True,
            primary_error="Gemini falhou no teste.",
        )

    def generate_image(self, **kwargs):
        raise RuntimeError("não usado")

    def generate_audio(self, **kwargs):
        raise RuntimeError("não usado")


def test_chat_endpoint_reports_lm_studio_fallback(monkeypatch):
    monkeypatch.setattr(chatbot_service, "LLMService", FakeLLMService)
    monkeypatch.setattr(
        chatbot_service,
        "get_domain_collection",
        lambda: (_ for _ in ()).throw(RuntimeError("Chroma vazio")),
    )

    client = TestClient(app)
    response = client.post(
        "/api/chat",
        json={
            "prompt": "Explique um modelo populacional em biologia quantitativa.",
            "session_id": "teste-fallback",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider_used"] == "lm_studio"
    assert data["fallback_used"] is True
    assert data["mode"] == "lm_studio_rag_unavailable"
    assert data["provider_error"] == "Gemini falhou no teste."