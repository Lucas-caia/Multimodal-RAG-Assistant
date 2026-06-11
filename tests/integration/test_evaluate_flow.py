from fastapi.testclient import TestClient

from app import app


def test_evaluate_endpoint_returns_scores():
    client = TestClient(app)

    response = client.post(
        "/api/evaluate",
        json={
            "question": "Explique crescimento logístico em biologia quantitativa.",
            "answer": "O modelo logístico usa uma equação diferencial com taxa de crescimento e capacidade de suporte.",
            "contexts": ["Crescimento logístico é usado para populações com capacidade de suporte."],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert 0 <= data["final_score"] <= 1
    assert "faithfulness" in data["metrics"]
    assert data["evaluator"] in {"gemini_llm_judge", "heuristic_fallback"}
