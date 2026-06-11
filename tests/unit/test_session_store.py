from session_store import InMemorySessionStore


def test_session_store_keeps_recent_history_only():
    store = InMemorySessionStore(max_messages=4, max_message_chars=100)
    sid = "main"

    for idx in range(4):
        store.append_turn(sid, f"pergunta {idx}", f"resposta {idx}")

    history = store.get_history(sid)

    assert len(history) == 4
    assert history[0]["content"] == "pergunta 2"
    assert history[-1]["content"] == "resposta 3"


def test_session_store_clear():
    store = InMemorySessionStore()
    store.append_turn("abc", "oi", "olá")

    result = store.clear("abc")

    assert result["removed_messages"] == 2
    assert store.get_history("abc") == []
