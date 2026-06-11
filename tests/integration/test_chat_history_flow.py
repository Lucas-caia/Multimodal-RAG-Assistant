from fastapi.testclient import TestClient

import chatbot_service
from app import app
from llm_service import LLMResult


class FakeLLMService:
    def generate_answer(self, **kwargs):
        history = kwargs.get("conversation_history") or []
        suffix = f" Histórico recebido: {len(history)} mensagem(ns)."
        return LLMResult(
            answer="Resposta com memória." + suffix,
            provider_used="gemini",
            fallback_used=False,
        )

    def generate_image(self, **kwargs):
        raise RuntimeError("não usado")

    def generate_audio(self, **kwargs):
        raise RuntimeError("não usado")


def test_chat_history_endpoint_accumulates_turns(monkeypatch):
    monkeypatch.setattr(chatbot_service, "LLMService", FakeLLMService)
    monkeypatch.setattr(chatbot_service, "get_domain_collection", lambda: (_ for _ in ()).throw(RuntimeError("Chroma vazio")))

    client = TestClient(app)
    session_id = "teste-history-flow"
    client.delete(f"/api/chat/history?session_id={session_id}")

    first = client.post("/api/chat", json={"prompt": "Explique crescimento logístico.", "session_id": session_id})
    second = client.post("/api/chat", json={"prompt": "Agora dê um exemplo disso.", "session_id": session_id})
    history = client.get(f"/api/chat/history?session_id={session_id}")

    assert first.status_code == 200
    assert second.status_code == 200
    data = history.json()
    assert data["count"] == 4
    assert "Histórico recebido: 2" in second.json()["answer"]
