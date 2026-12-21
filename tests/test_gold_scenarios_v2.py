import json
from pathlib import Path

from app.services.catalog import catalog
from app.services.structured_reading import (
    StructuredReading,
    _field_budgets,
    _response_schema,
    build_reading_facts,
    render_reading,
    resolve_spread_positions,
)

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "benchmarks" / "gold_scenarios_v2.jsonl"


def _scenarios():
    return [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line]


def test_all_32_v2_gold_scenarios_match_code_owned_facts_and_mock_rendering():
    scenarios = _scenarios()
    assert len(scenarios) == 32
    _, spreads, _ = catalog("jane_austen")
    cards, _, _ = catalog("jane_austen")
    spreads_by_id = {spread["id"]: spread for spread in spreads}
    cards_by_id = {card["id"]: card for card in cards}

    for scenario in scenarios:
        spread_id = scenario["spread_id"]
        clarifier = bool(scenario["clarifier"])
        draws = [
            {
                "position_n": index,
                "card_id": item["card_id"],
                "reversed": item["reversed"],
            }
            for index, item in enumerate(scenario["draw"], start=1)
        ]
        positions = resolve_spread_positions(spread_id, clarifier=clarifier)
        facts = build_reading_facts(
            draws,
            positions=positions,
            spread_id=spread_id,
            clarifier=clarifier,
        )
        expected = scenario["expected"]

        assert len(facts["positions"]) == expected["n_positions"], scenario["id"]
        for actual, source in zip(facts["positions"], scenario["draw"], strict=True):
            card = cards_by_id[source["card_id"]]
            orientation = "reversed" if source["reversed"] else "upright"
            assert actual["card_id"] == source["card_id"], scenario["id"]
            assert actual["orientation"] == orientation, scenario["id"]
            assert actual["model_context"] == card["model_context"][orientation], scenario["id"]
            assert actual["art_line"] == card.get("art_line"), scenario["id"]
        for key, value in expected["counts"].items():
            assert facts["counts"][key] == value, (scenario["id"], key)
        motifs = [{key: item[key] for key in ("type", "key", "count")} for item in facts["motifs"]]
        assert motifs == expected["motifs"], scenario["id"]
        assert facts["background"] == expected["background"], scenario["id"]

        facts["spread_title"] = spreads_by_id[spread_id]["name_ru"]
        schema = _response_schema(facts, _field_budgets())
        assert schema["properties"]["positions"]["minItems"] == expected["n_positions"]
        assert schema["properties"]["positions"]["maxItems"] == expected["n_positions"]

        mock = StructuredReading.model_validate(
            {
                "positions": [
                    {
                        "position_id": item["position_id"],
                        "card_id": item["card_id"],
                        "orientation": item["orientation"],
                        "interpretation": (
                            "Карта показывает один из аспектов вопроса и предлагает "
                            "рассмотреть его спокойно."
                        ),
                        "position_fit": "fit",
                    }
                    for item in facts["positions"]
                ],
                "synthesis": (
                    "В раскладе соседствуют несколько тем, которые стоит рассмотреть отдельно."
                ),
                "advice": "Сопоставьте факты и выберите один посильный следующий шаг.",
            }
        )
        plain, messages = render_reading(mock, facts, signature="Расклад — повод для размышления.")
        assert plain
        assert messages
        assert all(len(message) <= 4000 for message in messages), scenario["id"]

        if scenario["id"] == "g12_year13_clarifier_14":
            long_reading = StructuredReading.model_validate(
                {
                    "positions": [
                        {
                            "position_id": item["position_id"],
                            "card_id": item["card_id"],
                            "orientation": item["orientation"],
                            "interpretation": "Смысл карты раскрывается в рамках этой позиции. "
                            * 7,
                            "position_fit": "fit",
                        }
                        for item in facts["positions"]
                    ],
                    "synthesis": "Общая картина складывается из нескольких самостоятельных тем. "
                    * 8,
                    "advice": "Сопоставьте значения карт и выберите один посильный шаг. " * 5,
                }
            )
            _, long_messages = render_reading(long_reading, facts)
            assert len(long_messages) > 1
            assert all(len(message) <= 4000 for message in long_messages)
