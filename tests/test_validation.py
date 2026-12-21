import pytest

from app.services.validation import (
    SpreadProposal,
    has_positive_card_mention,
    validate_interpretation,
)
from app.worker.engine import is_crisis, propose_spread


def test_spread_schema_requires_sequential_positions():
    with pytest.raises(ValueError):
        SpreadProposal(
            mode="custom", name="Test", positions=[{"n": 2, "title": "A", "meaning": "B"}]
        )


def test_catalog_proposal_uses_valid_spread():
    spread, flags = propose_spread("Что важно?", None)
    assert SpreadProposal.model_validate(spread)
    assert flags


def test_interpretation_checks_all_cards():
    assert validate_interpretation("Шут и Мир", ["Шут", "Башня", "Мир"]) == [
        "Не упомянуты карты: Башня"
    ]


def test_interpretation_does_not_flag_card_explicitly_marked_absent():
    text = "Цепочка: Луна есть, Солнце — здесь отсутствует, Суд — отсутствует."
    assert validate_interpretation(text, ["Луна"]) == []
    assert not has_positive_card_mention(text, "Солнце")
    assert has_positive_card_mention("Солнце показывает ясность.", "Солнце")


def test_interpretation_still_flags_positive_mention_of_undrawn_card():
    assert validate_interpretation("Солнце показывает ясность и успех.", ["Солнце"]) == []
    assert validate_interpretation("Солнце показывает ясность и успех.", ["Луна"]) == [
        "Не упомянуты карты: Луна"
    ]


def test_crisis_detection():
    assert is_crisis("Я не хочу жить")
    assert not is_crisis("Что будет с моей работой?")
