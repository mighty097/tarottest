from types import SimpleNamespace

from app.worker import engine


def _payload() -> dict:
    return {
        "question": "Как подойти к задаче?",
        "deck": "jane_austen",
        "spread_id": "one_card",
        "draws": [{"position_n": 1, "card_id": "maj_00_fool", "reversed": False}],
    }


def test_real_worker_defaults_to_structured_pipeline(monkeypatch) -> None:
    monkeypatch.setattr(
        engine, "get_settings", lambda: SimpleNamespace(reading_pipeline="structured")
    )
    monkeypatch.setattr(
        engine,
        "catalog",
        lambda _deck: ([{"id": "maj_00_fool", "name_ru": "Шут"}], [], {}),
    )

    from app.services import structured_reading

    monkeypatch.setattr(
        structured_reading,
        "interpret_structured_reading",
        lambda _payload: {
            "text": "Черновик",
            "model": "qwen3.5:9b",
            "flags": ["review"],
            "structured": {"positions": []},
            "facts": {"positions": []},
            "calls": 1,
            "elapsed_ms": 1234,
            "metrics": {
                "diagnostic_trace": {
                    "position_causality": [{"position_id": "p1", "excerpt": "Причинная связь"}],
                    "synthesis_causality": [],
                    "repair_no_change": [],
                }
            },
        },
    )

    result = engine.interpret_result(_payload(), mock=False)

    assert result == {
        "text": "Черновик",
        "model": "qwen3.5:9b",
        "flags": ["review"],
        "flag_details": [],
        "pipeline": "structured",
        "structured": {"positions": []},
        "facts": {"positions": []},
        "telegram_html": None,
        "metrics": {
            "calls": 1,
            "elapsed_ms": 1234,
            "diagnostic_trace": {
                "position_causality": [{"position_id": "p1", "excerpt": "Причинная связь"}],
                "synthesis_causality": [],
                "repair_no_change": [],
            },
        },
    }


def test_legacy_pipeline_is_available_only_when_explicitly_selected(monkeypatch) -> None:
    monkeypatch.setattr(engine, "get_settings", lambda: SimpleNamespace(reading_pipeline="legacy"))
    monkeypatch.setattr(
        engine,
        "catalog",
        lambda _deck: ([{"id": "maj_00_fool", "name_ru": "Шут"}], [], {}),
    )
    from app.services import ollama

    monkeypatch.setattr(ollama, "interpret_with_ollama", lambda _payload: ("old", "model", []))

    result = engine.interpret_result(_payload(), mock=False)

    assert result["text"] == "old"
    assert result["pipeline"] == "legacy"
    assert result["structured"] is None


def test_sensitive_language_is_flagged_conservatively_without_auto_rejection():
    assert engine.is_sensitive("Мне очень тяжело, не вижу, зачем всё это")
    assert engine.is_sensitive("Не могу больше, всё бессмысленно")
    assert engine.is_sensitive("I can't go on")
    assert not engine.is_sensitive("Как улучшить отношения с коллегой?")
    assert engine.is_crisis("Не хочу жить")
