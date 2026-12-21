import json

from app.services.catalog import catalog
from app.services.ollama import OllamaClient, interpret_with_ollama, propose_spread_with_ollama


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
