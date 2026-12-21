import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from app.api.routes import LabReadingInput, lab_available, lab_user
from app.services.catalog import catalog
from app.services.lab_run_log import append_lab_run
from app.services.ollama import OllamaClient
from app.services.reading_facts_reference import validate_manual_text
from app.services.reading_validation import validate_position_alignment, validate_synthesis_claims
from app.services.structured_reading import (
    WHAT_WILL_HAPPEN_DAY_POSITIONS,
    WHAT_WILL_HAPPEN_POSITIONS,
    StructuredReading,
    _field_budgets,
    _response_schema,
    build_reading_facts,
    interpret_structured_reading,
    reconcile_ending_targets,
    render_reading,
    resolve_spread_positions,
    sanitize_reading_prose,
)


def sample_draws():
    return [
        {"position_n": index, "card_id": card_id, "reversed": index == 2}
        for index, card_id in enumerate(
            ["candles_01", "candles_04", "candles_05", "candles_06", "candles_07"],
            start=1,
        )
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Расклад показывает путь от ожиданий к ясности.",
        "Расклад показывает переход от радостного прошлого через одиночество к устойчивости.",
        "Отдельно заметна тема перехода от тревоги к здравомыслию.",
        "Затем произойдёт переход к конструктивному сотрудничеству.",
        "Смена работы может стать шагом к стабильности.",
        "Выход из сложностей лежит через терпение.",
        "Это открывает путь к стабильности через осознанный труд.",
        "Обретение стабильной опоры через развитие мастерства.",
        (
            "Отдельно заметна тема, за которой следует прояснение ситуации; "
            "в итоге акцент смещается на работу."
        ),
        "Ключ к успеху — забота о ресурсах.",
        "Мягкое лидерство — ключевой ресурс для выхода из трудной ситуации.",
        "Это поможет построить устойчивость, чтобы получить результат.",
    ],
)
def test_synthesis_validator_catches_narrative_causality(text):
    assert validate_synthesis_claims(text)


def test_synthesis_validator_allows_neutral_theme_comparison():
    assert (
        validate_synthesis_claims(
            "В раскладе рядом стоят тема доверия и практический вопрос ресурсов."
        )
        == []
    )


def test_lab_run_log_appends_complete_private_jsonl_record(tmp_path, monkeypatch):
    from app.core.config import get_settings

    log_path = tmp_path / "lab_runs.jsonl"
    monkeypatch.setattr(get_settings(), "lab_run_log_path", str(log_path))
    request_data = {
        "question": "Тестовый вопрос",
        "draws": [{"position_n": 1, "card_id": "quills_09", "reversed": False}],
    }
    result_data = {
        "text": "Итоговая трактовка",
        "flags": ["Нужна ручная проверка"],
        "raw_model_response": '{"positions": []}',
    }

    run_id = append_lab_run(request_data, result_data)
    record = json.loads(log_path.read_text(encoding="utf-8"))

    assert record["run_id"] == run_id
    assert record["request"] == request_data
    assert record["result"] == result_data
    assert log_path.stat().st_mode & 0o777 == 0o600


def test_facts_builder_uses_orientation_and_computes_counts():
    facts = build_reading_facts(sample_draws())
    assert len(facts["positions"]) == 5
    assert facts["positions"][1]["orientation"] == "reversed"
    assert facts["positions"][1]["meaning"] == next(
        card["meaning_reversed"] for card in catalog()[0] if card["id"] == "candles_04"
    )
    assert facts["counts"]["reversed"] == 1
    assert facts["counts"]["strong_repeated_number_motifs"] == {}


def test_facts_builder_rejects_missing_or_non_string_card_ids():
    draws = sample_draws()
    draws[0].pop("card_id")
    with pytest.raises(ValueError, match="должен быть задан card_id"):
        build_reading_facts(draws)
    draws = sample_draws()
    draws[0]["card_id"] = 42
    with pytest.raises(ValueError, match="должен быть задан card_id"):
        build_reading_facts(draws)


def test_six_card_day_spread_builds_exact_positions_and_reversed_meaning():
    draws = [
        {"position_n": 1, "card_id": "quills_09", "reversed": False},
        {"position_n": 2, "card_id": "coins_lord", "reversed": False},
        {"position_n": 3, "card_id": "teacups_09", "reversed": False},
        {"position_n": 4, "card_id": "teacups_lady", "reversed": False},
        {"position_n": 5, "card_id": "candles_02", "reversed": False},
        {"position_n": 6, "card_id": "coins_01", "reversed": True},
    ]
    facts = build_reading_facts(draws, positions=WHAT_WILL_HAPPEN_DAY_POSITIONS)
    assert len(facts["positions"]) == 6
    assert [item["position_id"] for item in facts["positions"]] == [
        "main_event",
        "what_pleases",
        "what_saddens",
        "what_surprises",
        "what_begins",
        "what_ends",
    ]
    assert facts["positions"][5]["meaning"] == next(
        card["meaning_reversed"] for card in catalog()[0] if card["id"] == "coins_01"
    )
    assert facts["counts"]["pip_numbers"][9] == 2
    assert facts["counts"]["strong_repeated_number_motifs"] == {}


def test_position_alignment_surfaces_positive_card_conflict_and_model_tension():
    draws = [
        {"position_n": 1, "card_id": "quills_09", "reversed": False},
        {"position_n": 2, "card_id": "coins_lord", "reversed": False},
        {"position_n": 3, "card_id": "teacups_09", "reversed": False},
        {"position_n": 4, "card_id": "teacups_lady", "reversed": False},
        {"position_n": 5, "card_id": "candles_02", "reversed": False},
        {"position_n": 6, "card_id": "coins_01", "reversed": True},
    ]
    facts = build_reading_facts(draws, positions=WHAT_WILL_HAPPEN_DAY_POSITIONS)
    answers = [
        {
            "position_id": fact["position_id"],
            "position_fit": "fit",
            "position_reason": "Значение карты отвечает смыслу этой позиции.",
            "interpretation": "Общее описание значения карты.",
            "ending_target": "",
        }
        for fact in facts["positions"]
    ]

    flags = validate_position_alignment(answers, facts)
    assert any("поддерживающая прямая карта" in flag for flag in flags)
    answers[2]["position_fit"] = "tension"
    flags = validate_position_alignment(answers, facts)
    assert any("смысловое напряжение" in flag for flag in flags)


@pytest.mark.parametrize(
    "draws, message",
    [
        (sample_draws()[:4], "ровно 5 карт"),
        (
            [
                {"position_n": index, "card_id": "candles_01", "reversed": False}
                for index in range(1, 6)
            ],
            "не должны повторяться",
        ),
    ],
)
def test_facts_builder_rejects_incomplete_or_repeated_draws(draws, message):
    with pytest.raises(ValueError, match=message):
        build_reading_facts(draws)


def test_lab_api_input_requires_five_unique_cards_and_sequential_positions():
    with pytest.raises(ValueError):
        LabReadingInput(
            question="Что будет?",
            draws=[
                {"position_n": index, "card_id": "candles_01", "reversed": False}
                for index in range(1, 6)
            ],
        )
    valid = LabReadingInput(question="Что будет?", draws=sample_draws())
    assert len(valid.draws) == 5


def test_lab_api_input_accepts_six_card_day_spread():
    draws = [
        {"position_n": 1, "card_id": "quills_09"},
        {"position_n": 2, "card_id": "coins_lord"},
        {"position_n": 3, "card_id": "teacups_09"},
        {"position_n": 4, "card_id": "teacups_lady"},
        {"position_n": 5, "card_id": "candles_02"},
        {"position_n": 6, "card_id": "coins_01", "reversed": True},
    ]
    valid = LabReadingInput(
        question="Что будет сегодня?", spread_id="what_will_happen_day_6", draws=draws
    )
    assert len(valid.draws) == 6


def test_lab_api_input_accepts_catalog_spreads_with_three_to_ten_cards():
    cases = (
        ("yes_no_3", 3),
        ("career_5", 5),
        ("horseshoe_7", 7),
        ("celtic_cross", 10),
    )
    for spread_id, count in cases:
        draws = [
            {"position_n": index, "card_id": catalog()[0][index - 1]["id"]}
            for index in range(1, count + 1)
        ]
        request = LabReadingInput(question="Проверочный вопрос", spread_id=spread_id, draws=draws)
        assert len(request.draws) == count


def test_catalog_spread_positions_preserve_titles_and_position_meanings():
    positions = resolve_spread_positions("career_5", "jane_austen")
    assert len(positions) == 5
    assert positions[0]["title"] == "Где вы сейчас"
    assert "Текущее положение на работе" in positions[0]["reading_focus"]
    assert positions[-1]["id"] == "position_5"


def test_position_focus_adds_specific_rules_for_obstacle_and_yes_no_positions():
    obstacle = resolve_spread_positions("three_situation_obstacle_advice")[1]["reading_focus"]
    yes_no = resolve_spread_positions("yes_no_3")[2]["reading_focus"]
    helps = resolve_spread_positions("career_5")[1]["reading_focus"]
    single_yes_no = resolve_spread_positions("yes_no_1")[0]["reading_focus"]
    assert "не придумывай" in obstacle.lower()
    assert "yes_no" in yes_no
    assert "конкретный ресурс" in helps
    assert "полю yes_no" in single_yes_no


def test_response_schema_requests_only_compact_position_fit_self_audit():
    day_draws = [
        {"position_n": index, "card_id": card_id, "reversed": False}
        for index, card_id in enumerate(
            ["quills_09", "coins_lord", "teacups_09", "teacups_lady", "candles_02", "coins_01"],
            start=1,
        )
    ]
    facts = build_reading_facts(day_draws, positions=WHAT_WILL_HAPPEN_DAY_POSITIONS)
    schema = _response_schema(facts)
    item_schemas = schema["properties"]["positions"]["items"]["oneOf"]
    for fact, item in zip(facts["positions"], item_schemas, strict=True):
        assert item["properties"]["card_id"]["enum"] == [fact["card_id"]]
        assert item["properties"]["orientation"]["enum"] == [fact["orientation"]]
        assert item["properties"]["position_fit"]["enum"] == ["fit", "tension", "unclear"]
        assert "position_reason" not in item["properties"]
        assert "ending_target" not in item["properties"]
    assert "uncertainties" not in schema["properties"]

    other_facts = build_reading_facts(sample_draws())
    other_schema = _response_schema(other_facts)
    other_item_schemas = other_schema["properties"]["positions"]["items"]["oneOf"]
    assert all("ending_target" not in item["properties"] for item in other_item_schemas)


def test_pydantic_defaults_legacy_self_audit_fields_without_requesting_them():
    base = {
        "positions": [
            {
                "position_id": "situation",
                "card_id": "candles_01",
                "orientation": "upright",
                "interpretation": "Ситуация требует внимания.",
                "position_fit": "fit",
            }
        ],
        "synthesis": "Есть несколько важных тем.",
        "advice": "Сопоставьте факты.",
    }
    reading = StructuredReading.model_validate(base)
    assert reading.positions[0].position_reason == ""
    assert reading.positions[0].ending_target == ""
    assert reading.uncertainties == []


def test_field_budgets_come_from_v2_rules_and_do_not_scale_with_spread_size():
    budgets = _field_budgets()
    assert budgets["interpretation_schema"] == 350
    assert budgets["synthesis_schema"] == 600
    assert budgets["advice_schema"] == 350
    assert budgets["interpretation_target"] < budgets["interpretation_schema"]
    assert budgets["synthesis_target"] < budgets["synthesis_schema"]
    assert budgets["advice_target"] < budgets["advice_schema"]


def test_fourteen_card_spread_with_clarifier_is_supported():
    spread = resolve_spread_positions("year_12", "jane_austen", clarifier=True)
    assert len(spread) == 14
    assert spread[-1]["title"] == "Уточнение"
    cards = catalog()[0]
    draws = [
        {"position_n": index, "card_id": cards[index - 1]["id"], "reversed": False}
        for index in range(1, 15)
    ]
    request = LabReadingInput(
        question="Проверка 14 карт",
        spread_id="year_12",
        clarifier=True,
        draws=draws,
    )
    assert len(request.draws) == 14


def test_renderer_escapes_dynamic_html_and_includes_art_background_and_signature():
    reading = StructuredReading.model_validate(
        {
            "positions": [
                {
                    "position_id": "position_1",
                    "card_id": "candles_01",
                    "orientation": "upright",
                    "interpretation": "Смысл <важен> и не должен ломать HTML.",
                    "position_fit": "fit",
                    "position_reason": "Значение прямо отвечает позиции.",
                    "ending_target": "",
                }
            ],
            "synthesis": "Вывод & наблюдение.",
            "advice": "Совет без <тегов>.",
            "uncertainties": [],
        }
    )
    facts = {
        "spread_title": "Расклад <A&B>",
        "positions": [
            {
                "position_id": "position_1",
                "position_n": 1,
                "position_title": "Ситуация <сейчас>",
                "card_name": "Туз & Подсвечники",
                "orientation": "upright",
                "art_line": "На карте <дом> & сад.",
            }
        ],
        "background": ["Фон & контекст."],
    }

    plain, chunks = render_reading(reading, facts, user_name="A&B", signature="Подпись <ok>")

    html = "\n".join(chunks)
    assert "На карте <дом> & сад." in plain
    assert "Фон & контекст." in plain
    assert "<b>Расклад &lt;A&amp;B&gt;</b>" in html
    assert "Туз &amp; Подсвечники" in html
    assert "&lt;важен&gt;" in html
    assert "На карте &lt;дом&gt; &amp; сад." in html
    assert "Подпись &lt;ok&gt;" in html
    assert "<script>" not in html


def test_structured_flags_separate_blockers_from_story_information(monkeypatch):
    draws = [
        {"position_n": index, "card_id": card_id, "reversed": False}
        for index, card_id in enumerate(
            ["teacups_lady", "candles_03", "coins_lord", "quills_09", "coins_01"],
            start=1,
        )
    ]
    response = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "upright",
                "interpretation": (
                    "Дарси появляется в этой трактовке без основания."
                    if position["n"] == 1
                    else "Карта показывает отдельный аспект вопроса."
                ),
                "position_fit": "fit",
                "position_reason": "Значение карты отвечает смыслу этой позиции.",
                "ending_target": "",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "В раскладе соседствуют несколько тем.",
        "advice": "Сопоставьте факты перед следующим шагом.",
        "uncertainties": [],
    }
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append(schema)
        if len(calls) == 1:
            return json.dumps(response, ensure_ascii=False)
        key = schema["required"][0]
        return json.dumps({key: response["positions"][0]["interpretation"]}, ensure_ascii=False)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {"question": "Как разобраться?", "draws": draws, "deck": "jane_austen"}
    )

    severities = {flag["severity"] for flag in result["flag_details"]}
    assert "blocker" in severities
    assert "info" in severities
    assert any(flag["code"] == "unsupported_name" for flag in result["flag_details"])
    assert any(flag["code"] == "story_evidence_missing" for flag in result["flag_details"])
    assert any("Дарси" in flag for flag in result["flags"])


def test_manual_text_validation_clears_only_corrected_blockers():
    previous = [
        {
            "severity": "blocker",
            "code": "unsupported_name",
            "where": "position_1",
            "detail": "Дарси",
            "message": "В тексте упомянуто имя Дарси.",
        },
        {
            "severity": "info",
            "code": "story_evidence_missing",
            "where": "story_layer",
            "detail": "нет записи",
            "message": "Нет отдельной записи первичного текста.",
        },
    ]

    corrected = validate_manual_text("Здесь нет неподтверждённых имён.", 2500, previous, "Дарси.")
    still_bad = validate_manual_text("Дарси всё же упомянут.", 2500, previous, "Дарси.")

    assert [flag["code"] for flag in corrected] == ["story_evidence_missing"]
    assert any(flag["code"] == "unsupported_name" for flag in still_bad)


def test_structured_reading_allows_headroom_above_prompt_targets():
    reading = StructuredReading.model_validate(
        {
            "positions": [
                {
                    "position_id": "situation",
                    "card_id": "candles_01",
                    "orientation": "upright",
                    "interpretation": "И" * 400,
                    "position_fit": "fit",
                    "position_reason": "Значение прямо отвечает позиции.",
                    "ending_target": "",
                }
            ],
            "synthesis": "С" * 600,
            "advice": "А" * 350,
            "uncertainties": ["Н" * 150],
        }
    )
    assert len(reading.positions[0].interpretation) == 400
    assert len(reading.synthesis) == 600


def test_synthesis_causal_language_is_flagged_for_review():
    flags = validate_synthesis_claims(
        "Тревога приведёт к отказу от плана, поэтому появится новая возможность."
    )
    assert flags
    assert validate_synthesis_claims("Если вы готовы к новому взгляду, союз сработает.")
    assert validate_synthesis_claims("Успех зависит от вашей способности довериться интуиции.")
    assert validate_synthesis_claims("Прошлое создало основу, что раскроет новую перспективу.")
    assert validate_synthesis_claims("Усилия дадут плоды при условии терпения.")
    assert validate_synthesis_claims("Решение зависит от готовности пересмотреть условия.")
    assert validate_synthesis_claims("Итог зависит от готовности изменить взгляд на ситуацию.")
    assert validate_synthesis_claims("Прошлое уединение дало мудрость.")
    assert validate_synthesis_claims("Ясность создаёт основу для принятия решения.")
    assert validate_synthesis_claims("Гармония внутри требует отпускания снаружи.")
    assert validate_synthesis_claims("Внутренняя ясность позволяет увидеть завершение цикла.")
    assert validate_synthesis_claims("Устойчивость придёт через терпение.")
    assert validate_synthesis_claims("Стабильность достигается через баланс.")
    assert validate_synthesis_claims("В раскладе соседствуют тревога и желание перемен.") == []


def test_pipeline_repairs_causal_synthesis_without_rewriting_other_fields(monkeypatch):
    draws = sample_draws()
    response = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": f"Позиция {position['n']}: значение карты важно для вопроса.",
                "position_fit": "fit",
                "position_reason": "Значение карты отвечает смыслу этой позиции.",
                "ending_target": "",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "Тревога приведёт к отказу от плана.",
        "advice": "Сопоставьте факты перед следующим шагом.",
        "uncertainties": [],
    }
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append(schema)
        if len(calls) == 1:
            return json.dumps(response, ensure_ascii=False)
        assert schema["required"] == ["synthesis"]
        return json.dumps(
            {"synthesis": "В раскладе соседствуют тревога и желание перемен."},
            ensure_ascii=False,
        )

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {"question": "Как разобраться в ситуации?", "draws": draws, "deck": "jane_austen"}
    )
    assert result["calls"] == 2
    assert len(calls) == 2
    assert result["structured"]["synthesis"] == "В раскладе соседствуют тревога и желание перемен."
    assert not any("причинно-следственной связью" in flag for flag in result["flags"])


def test_pipeline_regenerates_fields_that_reach_schema_length_caps(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    f"Позиция {position['n']}: карта раскрывает отдельный аспект вопроса."
                ),
                "position_fit": "fit",
                "position_reason": "Значение карты отвечает смыслу этой позиции.",
                "ending_target": "",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "С" * 600,
        "advice": "А" * 350,
        "uncertainties": [],
    }
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append(schema)
        if len(calls) == 1:
            return json.dumps(initial, ensure_ascii=False)
        assert schema["properties"]["synthesis"]["maxLength"] == 700
        assert schema["properties"]["advice"]["maxLength"] == 400
        return json.dumps(
            {
                "synthesis": "В раскладе соседствуют напряжение и стремление к устойчивости.",
                "advice": "Сопоставьте доступные факты и выберите один последовательный шаг.",
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {"question": "Как разобраться в ситуации?", "draws": draws, "deck": "jane_austen"}
    )
    assert result["calls"] == 2
    assert len(calls) == 2
    assert result["structured"]["synthesis"].startswith("В раскладе соседствуют")
    assert result["structured"]["advice"].startswith("Сопоставьте доступные факты")
    assert not any("оборванный фрагмент" in flag for flag in result["flags"])


def test_v2_catalog_accepts_twelve_positions_and_rejects_non_selectable_technique():
    assert len(resolve_spread_positions("year_12", "jane_austen")) == 13
    with pytest.raises(ValueError, match="Неизвестная или недоступная"):
        resolve_spread_positions("austen_card_connections", "jane_austen")
    with pytest.raises(ValueError):
        LabReadingInput(
            question="Проверка неподдерживаемой схемы",
            spread_id="austen_card_connections",
            draws=[{"position_n": 1, "card_id": "candles_01"}],
        )


def test_writer_receives_v2_model_context_and_background_but_no_counters(monkeypatch):
    draws = [
        {"position_n": index, "card_id": card_id, "reversed": False}
        for index, card_id in enumerate(
            ["candles_03", "coins_03", "quills_03", "candles_04", "coins_05"], start=1
        )
    ]
    response = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "upright",
                "interpretation": "Карта показывает отдельный аспект ситуации.",
                "position_fit": "fit",
                "position_reason": "Значение карты отвечает смыслу этой позиции.",
                "ending_target": "",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "В раскладе соседствуют несколько направлений внимания.",
        "advice": "Сопоставьте факты и выберите один небольшой шаг.",
        "uncertainties": [],
    }
    captured = {}

    def fake_chat(self, messages, *, schema=None):
        captured["system"] = messages[0]["content"]
        captured["user"] = messages[1]["content"]
        return json.dumps(response, ensure_ascii=False)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {"question": "Как разобраться?", "draws": draws, "deck": "jane_austen"}
    )

    assert result["facts"]["background"]
    assert "model_context" not in captured["system"]
    assert "Ключевые слова" in captured["user"]
    assert "Фон расклада" in captured["user"]
    assert '"counts"' not in captured["user"]
    assert '"suits"' not in captured["user"]
    assert '"pip_numbers"' not in captured["user"]
    assert '"ranks"' not in captured["user"]


def test_structured_pipeline_interprets_catalog_spread(monkeypatch):
    draws = [
        {"position_n": index, "card_id": card_id, "reversed": index in {2, 4}}
        for index, card_id in enumerate(
            ["coins_08", "quills_09", "candles_05", "teacups_02", "coins_01"], start=1
        )
    ]
    positions = resolve_spread_positions("career_5", "jane_austen")
    response = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    f"Позиция {position['n']}: учитывайте значение карты в этой роли."
                ),
                "position_fit": "fit",
                "position_reason": "Значение карты соотнесено с вопросом позиции.",
                "ending_target": "",
            }
            for position, draw in zip(positions, draws, strict=True)
        ],
        "synthesis": "Расклад показывает несколько сторон рабочей ситуации.",
        "advice": "Сопоставьте ресурсы и ограничения перед следующим шагом.",
        "uncertainties": [],
    }

    def fake_chat(self, messages, *, schema=None):
        assert schema["properties"]["positions"]["maxItems"] == 5
        assert "Текущее положение на работе" in messages[1]["content"]
        return json.dumps(response, ensure_ascii=False)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Как будет складываться моя работа?",
            "deck": "jane_austen",
            "spread_id": "career_5",
            "draws": draws,
        }
    )
    assert "Расклад «Карьера и работа» — 5 карт" in result["text"]
    assert "Где вы сейчас" in result["text"]
    assert result["facts"]["positions"][1]["orientation"] == "reversed"


def test_custom_spread_can_append_v2_clarifier_position(monkeypatch):
    positions = [
        {"n": 1, "title": "Основная тема", "meaning": "Что происходит"},
        {"n": 2, "title": "Ресурс", "meaning": "Что помогает"},
    ]
    draws = [
        {"position_n": 1, "card_id": "candles_01", "reversed": False},
        {"position_n": 2, "card_id": "coins_02", "reversed": True},
        {"position_n": 3, "card_id": "teacups_03", "reversed": False},
    ]
    response = {
        "positions": [
            {
                "position_id": position_id,
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": "Карта раскрывает самостоятельную сторону вопроса.",
                "position_fit": "fit",
            }
            for position_id, draw in zip(
                ("position_1", "position_2", "clarifier"), draws, strict=True
            )
        ],
        "synthesis": "Три позиции дополняют общую картину.",
        "advice": "Сопоставьте значения карт.",
    }

    def fake_chat(self, messages, *, schema=None):
        assert schema["properties"]["positions"]["maxItems"] == 3
        assert schema["properties"]["positions"]["items"]["oneOf"][2]["properties"]["position_id"][
            "enum"
        ] == ["clarifier"]
        assert "<ADMIN_HINT>" in messages[1]["content"]
        assert "Сделай совет конкретнее" in messages[1]["content"]
        return json.dumps(response, ensure_ascii=False)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Что важно учесть?",
            "deck": "jane_austen",
            "spread": {"name_ru": "Авторская схема"},
            "positions": positions,
            "clarifier": True,
            "hint": "Сделай совет конкретнее",
            "draws": draws,
        }
    )
    assert len(result["facts"]["positions"]) == 3
    assert result["facts"]["positions"][-1]["position_id"] == "clarifier"
    assert result["facts"]["positions"][-1]["position_title"] == "Уточнение"
    assert "Уточнение" in result["text"]


def test_local_lab_access_is_loopback_only_and_explicitly_enabled(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.get_settings", lambda: SimpleNamespace(lab_local_test_mode=True)
    )

    def request_from(host):
        return Request(
            {
                "type": "http",
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/api/lab/available",
                "raw_path": b"/api/lab/available",
                "query_string": b"",
                "headers": [(b"host", b"127.0.0.1:8000")],
                "client": (host, 12345),
                "server": (host, 8000),
            }
        )

    local_request = request_from("127.0.0.1")
    assert lab_available(local_request) == {"available": True}
    assert lab_user(local_request, None)["user"]["id"] == -1
    remote_request = request_from("192.0.2.10")
    assert lab_available(remote_request) == {"available": False}
    with pytest.raises(HTTPException) as error:
        lab_user(remote_request, None)
    assert error.value.status_code == 401


def test_structured_pipeline_makes_one_schema_call_and_renders_all_cards(monkeypatch):
    draws = sample_draws()
    response = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": f"Интерпретация позиции {position['n']}.",
                "position_fit": "fit",
                "position_reason": "Значение карты прямо отвечает роли позиции.",
                "ending_target": "",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "Ситуация развивается постепенно.",
        "advice": "Сосредоточьтесь на одном проверяемом шаге.",
        "uncertainties": ["Сроки развития ситуации остаются открытыми."],
    }
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append((messages, schema))
        assert schema["properties"]["positions"]["maxItems"] == 5
        return json.dumps(response, ensure_ascii=False)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {"question": "Что будет в ближайшее время?", "draws": draws, "deck": "jane_austen"}
    )
    assert result["calls"] == 1
    assert len(calls) == 1
    assert len(result["structured"]["positions"]) == 5
    assert "Туз Подсвечников" in result["text"]
    assert "Четвёрка Подсвечников" in result["text"]
    assert "(перевёрнутая)" in result["text"]
    assert "Практический ориентир" in result["text"]
    assert result["retrieval"] == "not_used_card_ids_are_known"


def test_structured_reading_schema_rejects_missing_position():
    with pytest.raises(ValueError):
        StructuredReading.model_validate(
            {
                "positions": [],
                "synthesis": "Итог",
                "advice": "Совет",
                "uncertainties": [],
            }
        )


def test_structured_reading_schema_enforces_compact_field_budgets():
    with pytest.raises(ValueError):
        StructuredReading.model_validate(
            {
                "positions": [
                    {
                        "position_id": "situation",
                        "card_id": "candles_01",
                        "orientation": "upright",
                        "interpretation": "x" * 501,
                        "position_fit": "fit",
                        "position_reason": "Значение прямо отвечает позиции.",
                        "ending_target": "",
                    }
                ],
                "synthesis": "Итог",
                "advice": "Совет",
                "uncertainties": [],
            }
        )


def test_sanitizer_removes_dangling_model_fragments_without_cutting_full_sentences():
    reading = StructuredReading.model_validate(
        {
            "positions": [
                {
                    "position_id": "situation",
                    "card_id": "candles_01",
                    "orientation": "upright",
                    "interpretation": "Первая мысль завершена. А вторая оборвалась на слове",
                    "position_fit": "fit",
                    "position_reason": "Значение прямо отвечает позиции.",
                    "ending_target": "",
                }
            ],
            "synthesis": "Ситуация ясна. Но затем текст внезапно",
            "advice": "Проверьте факты.",
            "uncertainties": ["Неопределённость остаётся открытой.", "Второй пункт не завершён"],
        }
    )
    flags = sanitize_reading_prose(reading)
    assert reading.positions[0].interpretation == "Первая мысль завершена."
    assert reading.synthesis == "Ситуация ясна."
    assert reading.advice == "Проверьте факты."
    assert reading.uncertainties == ["Неопределённость остаётся открытой."]
    assert len(flags) == 3


def test_ending_target_prefers_a_card_keyword_already_present_in_interpretation():
    draws = [
        {"position_n": 1, "card_id": "quills_09", "reversed": False},
        {"position_n": 2, "card_id": "coins_lord", "reversed": False},
        {"position_n": 3, "card_id": "teacups_09", "reversed": False},
        {"position_n": 4, "card_id": "teacups_lady", "reversed": False},
        {"position_n": 5, "card_id": "candles_02", "reversed": False},
        {"position_n": 6, "card_id": "coins_01", "reversed": True},
    ]
    facts = build_reading_facts(draws, positions=WHAT_WILL_HAPPEN_DAY_POSITIONS)
    reading = StructuredReading.model_validate(
        {
            "positions": [
                {
                    "position_id": fact["position_id"],
                    "card_id": fact["card_id"],
                    "orientation": fact["orientation"],
                    "interpretation": (
                        "Шанс упущен или фундамент ненадёжен."
                        if fact["position_id"] == "what_ends"
                        else "Карта раскрывает отдельную сторону ситуации."
                    ),
                    "position_fit": "tension" if fact["position_id"] == "what_ends" else "fit",
                    "position_reason": "Значение карты отвечает смыслу этой позиции.",
                    "ending_target": (
                        "попытка быстрого получения выгоды"
                        if fact["position_id"] == "what_ends"
                        else ""
                    ),
                }
                for fact in facts["positions"]
            ],
            "synthesis": "Ситуация остаётся неоднозначной.",
            "advice": "Не торопитесь с решениями.",
            "uncertainties": [],
        }
    )
    reconcile_ending_targets(reading, facts)
    ending = next(item for item in reading.positions if item.position_id == "what_ends")
    assert ending.ending_target == "упущенный шанс"


def test_structured_pipeline_supports_six_card_day_spread(monkeypatch):
    draws = [
        {"position_n": 1, "card_id": "quills_09", "reversed": False},
        {"position_n": 2, "card_id": "coins_lord", "reversed": False},
        {"position_n": 3, "card_id": "teacups_09", "reversed": False},
        {"position_n": 4, "card_id": "teacups_lady", "reversed": False},
        {"position_n": 5, "card_id": "candles_02", "reversed": False},
        {"position_n": 6, "card_id": "coins_01", "reversed": True},
    ]
    response = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    f"Позиция {position['n']}: {draw['card_id']}; "
                    "завершается период нестабильного старта."
                    if position["id"] == "what_ends"
                    else f"Позиция {position['n']}: {draw['card_id']}."
                ),
                "position_fit": "fit",
                "position_reason": "Значение карты прямо отвечает роли позиции.",
                "ending_target": (
                    "период нестабильного старта" if position["id"] == "what_ends" else ""
                ),
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_DAY_POSITIONS, draws, strict=True)
        ],
        "synthesis": "Тревога соседствует с опорой и возможностью планирования.",
        "advice": "Проверяйте факты и не торопите события.",
        "uncertainties": [],
    }

    def fake_chat(self, messages, *, schema=None):
        assert schema["properties"]["positions"]["minItems"] == 6
        assert schema["properties"]["positions"]["maxItems"] == 6
        item_schemas = schema["properties"]["positions"]["items"]["oneOf"]
        assert item_schemas[0]["properties"]["interpretation"]["maxLength"] == 350
        assert schema["properties"]["synthesis"]["maxLength"] == 600
        assert schema["properties"]["advice"]["maxLength"] == 350
        return json.dumps(response, ensure_ascii=False)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Что будет сегодня?",
            "deck": "jane_austen",
            "spread_id": "what_will_happen_day_6",
            "draws": draws,
        }
    )
    assert len(result["structured"]["positions"]) == 6
    assert "Девятка Перьев" in result["text"]
    assert "Туз Монет" in result["text"]
    assert "6 карт" in result["text"]
    assert "Сюжетный слой" not in result["text"]
    assert "Сюжетный слой" in result["story_report"]


def test_pipeline_repairs_only_the_field_with_a_false_numeric_claim(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    "Число 4 повторяется и становится главным мотивом."
                    if position["n"] == 2
                    else f"Позиция {position['n']} раскрывает отдельную сторону вопроса."
                ),
                "position_fit": "fit",
                "position_reason": "Значение карты прямо отвечает роли позиции.",
                "ending_target": "",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "Ситуация развивается постепенно.",
        "advice": "Сосредоточьтесь на одном проверяемом шаге.",
        "uncertainties": [],
    }
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append(schema)
        if len(calls) == 1:
            return json.dumps(initial, ensure_ascii=False)
        assert schema["required"] == ["position_influences"]
        return json.dumps(
            {"position_influences": "Четвёрка обращает внимание на устойчивость опоры."},
            ensure_ascii=False,
        )

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {"question": "Что будет?", "draws": draws, "deck": "jane_austen"}
    )
    assert result["calls"] == 2
    assert len(calls) == 2
    assert len(result["raw_model_responses"]) == 2
    assert "Число 4 повторяется" not in result["text"]
    assert not any("число 4" in flag.lower() for flag in result["flags"])
