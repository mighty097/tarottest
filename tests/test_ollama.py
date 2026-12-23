import json

import numpy as np

from app.services.catalog import catalog
from app.services.ollama import OllamaClient, interpret_with_ollama, propose_spread_with_ollama


def test_ollama_json_chat_disables_thinking_and_records_runtime_metrics(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "message": {"content": '{"ok":true}', "thinking": ""},
                "total_duration": 2_000_000,
                "load_duration": 100_000,
                "prompt_eval_duration": 300_000,
                "eval_duration": 500_000,
                "prompt_eval_count": 20,
                "eval_count": 8,
                "done_reason": "stop",
            }

    def fake_post(url, *, json, timeout):
        captured.update({"url": url, "body": json, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr("app.services.ollama.httpx.post", fake_post)
    client = OllamaClient({"ollama_chat_model": "qwen3.5:9b", "temperature": 0.35})
    result = client.chat(
        [{"role": "user", "content": "Return JSON"}],
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
    )

    assert result == '{"ok":true}'
    assert captured["body"]["think"] is False
    assert captured["body"]["format"]["type"] == "object"
    assert captured["body"]["options"]["num_ctx"] == 16384
    assert client.call_metrics[0]["thinking_chars"] == 0
    assert client.call_metrics[0]["prompt_eval_count"] == 20
    assert client.call_metrics[0]["eval_count"] == 8


def test_embedding_cache_is_invalidated_when_document_text_changes_but_id_does_not(tmp_path):
    documents = [{"id": "card_01", "title": "Карта", "text": "Старое описание"}]
    cache_path = tmp_path / "vectors.npz"
    np.savez_compressed(
        cache_path,
        ids=np.asarray(["card_01"]),
        vectors=np.asarray([[1.0]], dtype=np.float32),
        model=np.asarray("test-embedding-model"),
        fingerprint=np.asarray(OllamaClient._document_fingerprint(documents)),
    )

    with np.load(cache_path) as cached:
        assert OllamaClient._cache_matches(cached, documents, "test-embedding-model")
        changed = [{"id": "card_01", "title": "Карта", "text": "Новое описание"}]
        assert not OllamaClient._cache_matches(cached, changed, "test-embedding-model")


def test_ollama_proposal_validates_and_uses_dataset_spread(monkeypatch):
    _, spreads, _ = catalog()
    selected = next(item for item in spreads if item["id"] == "three_ppf")
    response = json.dumps(
        {
            "mode": "use_existing",
            "spread_id": selected["id"],
            "name": "Ignored model title",
            "positions": [{"n": 1, "title": "Invented", "meaning": "Invented"}],
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(OllamaClient, "chat", lambda self, messages, schema=None: response)
    result, flags = propose_spread_with_ollama("Вопрос", None)
    assert flags == []
    assert result["name"] == selected["name_ru"]
    assert len(result["positions"]) == len(selected["positions"])


def test_ollama_interpretation_flags_unverified_novel(monkeypatch):
    cards, _, _ = catalog()
    card = next(item for item in cards if item["name_ru"] == "Туз Подсвечников")
    monkeypatch.setattr(
        OllamaClient, "semantic_documents", lambda self, query, limit, deck_id="jane_austen": []
    )
    monkeypatch.setattr(
        OllamaClient,
        "chat",
        lambda self,
        messages,
        schema=None: "Туз Подсвечников предлагает терпение. Вспомните роман «Эмма».",
    )
    text, model, flags = interpret_with_ollama(
        {
            "question": "Как действовать?",
            "first_name": "Анна",
            "deck": "jane_austen",
            "spread": {"name_ru": "Одна карта", "positions": [{"n": 1, "title": "Совет"}]},
            "draws": [{"position_n": 1, "card_id": card["id"], "position_title": "Совет"}],
        }
    )
    assert "Туз Подсвечников" in text
    assert model == "qwen3.5:9b"
    assert any("неподтверждённые" in flag for flag in flags)
