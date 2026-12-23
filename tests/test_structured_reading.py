import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from app.api.routes import LabReadingInput, _visible_interpretation_flags, lab_available, lab_user
from app.services.catalog import catalog
from app.services.lab_run_log import append_lab_run
from app.services.ollama import OllamaClient
from app.services.reading_facts_reference import validate_manual_text
from app.services.reading_validation import (
    is_person_state_position,
    position_causality_severity,
    validate_auxiliary_future_promises,
    validate_card_meaning_polarity,
    validate_distribution_claims,
    validate_forecast_certainty,
    validate_monthly_question_alignment,
    validate_past_biographical_claims,
    validate_person_state_qualification,
    validate_position_alignment,
    validate_position_causal_claims,
    validate_position_contract_conflicts,
    validate_prose_language_integrity,
    validate_reading_claims,
    validate_synthesis_causal_overreach,
    validate_synthesis_claims,
)
from app.services.structured_reading import (
    WHAT_WILL_HAPPEN_DAY_POSITIONS,
    WHAT_WILL_HAPPEN_POSITIONS,
    StructuredPosition,
    StructuredReading,
    _build_writer_system_prompt,
    _field_budgets,
    _is_supported_parallel_phrase,
    _monthly_question_contract,
    _position_heading,
    _position_reading_focus,
    _position_response_contract,
    _response_schema,
    _strip_repeated_core_claim,
    build_reading_facts,
    interpret_structured_reading,
    reconcile_ending_targets,
    render_reading,
    resolve_spread_positions,
    sanitize_reading_prose,
    validate_position_completeness,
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
        "Первая карта усиливает желание сохранить привычное положение.",
        "Эти цепи мешают спокойному диалогу между позициями.",
        "Ресурс может прийти через отказ от прежних ожиданий.",
        "Старая тема трансформируется в новую возможность.",
        "Эта позиция создаёт фундамент для следующей.",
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


def test_card_meaning_polarity_flags_positive_independence_claim_against_reversed_meaning():
    facts = {
        "positions": [
            {
                "position_id": "outcome",
                "meaning": "Благополучие держится на чужих ресурсах; независимость под вопросом.",
            }
        ]
    }
    answers = [
        {
            "position_id": "outcome",
            "interpretation": (
                "Вероятный итог — обретение большей самостоятельности "
                "и финансовой устойчивости."
            ),
        }
    ]

    issues = validate_card_meaning_polarity(answers, facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "outcome"


def test_card_meaning_polarity_allows_interpretation_that_keeps_the_qualified_risk():
    facts = {
        "positions": [
            {
                "position_id": "outcome",
                "meaning": "Благополучие держится на чужих ресурсах; независимость под вопросом.",
            }
        ]
    }
    answers = [
        {
            "position_id": "outcome",
            "interpretation": (
                "Возможная тема результата — зависимость от внешних ресурсов "
                "и необходимость проверить финансовую опору."
            ),
        }
    ]

    assert validate_card_meaning_polarity(answers, facts) == []


def test_card_meaning_polarity_does_not_flag_positive_meaning_that_supports_independence():
    facts = {
        "positions": [
            {
                "position_id": "outcome",
                "meaning": (
                    "Заслуженный достаток и независимость; можно наслаждаться плодами труда."
                ),
            }
        ]
    }
    answers = [
        {
            "position_id": "outcome",
            "interpretation": "Сохранение независимости и самодостаточности остаётся важной темой.",
        }
    ]

    assert validate_card_meaning_polarity(answers, facts) == []


def test_card_meaning_polarity_does_not_flag_positive_term_qualified_as_a_risk():
    facts = {
        "positions": [
            {
                "position_id": "outcome",
                "meaning": "Благополучие держится на чужих ресурсах; независимость под вопросом.",
            }
        ]
    }
    answers = [
        {
            "position_id": "outcome",
            "interpretation": (
                "Вероятная тенденция — сохранение стабильности за счёт внешних ресурсов, "
                "но при этом сохраняется риск потери независимости и иллюзии достатка."
            ),
        }
    ]

    assert validate_card_meaning_polarity(answers, facts) == []


def test_position_tension_is_not_suppressed_by_generic_contextual_word_overlap():
    facts = {
        "positions": [
            {
                "position_id": "environment",
                "position_title": "Окружение и влияние на восприятие",
                "position_focus": "Люди и обстоятельства вокруг, влияющие на восприятие ситуации",
                "orientation": "upright",
            }
        ]
    }
    answers = [
        {
            "position_id": "environment",
            "position_fit": "tension",
            "interpretation": "Финансовые споры влияют на восприятие отношений.",
        }
    ]

    flags = validate_position_alignment(answers, facts)

    assert any("смысловое напряжение" in flag for flag in flags)


def test_structured_fact_background_does_not_apply_upright_rank_phrase_to_mixed_orientations():
    draws = [
        {"position_n": 1, "card_id": "candles_03", "reversed": False},
        {"position_n": 2, "card_id": "quills_03", "reversed": True},
        {"position_n": 3, "card_id": "coins_03", "reversed": True},
        {"position_n": 4, "card_id": "teacups_04", "reversed": False},
        {"position_n": 5, "card_id": "coins_08", "reversed": False},
    ]
    facts = build_reading_facts(draws)

    assert not any(motif["type"] == "rank" for motif in facts["motifs"])


def test_structured_fact_background_does_not_use_dominant_upright_phrase_for_mixed_rank():
    draws = [
        {"position_n": 1, "card_id": "candles_03", "reversed": False},
        {"position_n": 2, "card_id": "quills_03", "reversed": False},
        {"position_n": 3, "card_id": "coins_03", "reversed": False},
        {"position_n": 4, "card_id": "teacups_03", "reversed": True},
        {"position_n": 5, "card_id": "coins_08", "reversed": False},
    ]
    facts = build_reading_facts(draws)
    assert not any(motif["type"] == "rank" for motif in facts["motifs"])


def test_structured_fact_background_labels_reversed_rank_motif_without_upright_meaning():
    draws = [
        {"position_n": 1, "card_id": "candles_03", "reversed": True},
        {"position_n": 2, "card_id": "quills_03", "reversed": True},
        {"position_n": 3, "card_id": "coins_03", "reversed": True},
        {"position_n": 4, "card_id": "teacups_04", "reversed": False},
        {"position_n": 5, "card_id": "coins_08", "reversed": False},
    ]
    facts = build_reading_facts(draws)
    motif = next(item for item in facts["motifs"] if item["type"] == "rank")

    assert motif["orientation"] == "reversed"
    assert motif["count"] == 3
    assert "перевёрнутом положении" in motif["line"]
    assert "рост и расширение" not in motif["line"]


def test_structured_claim_validation_checks_numeric_major_and_court_counts():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        by_id["maj_00_fool"],
        by_id["maj_01_magician"],
        by_id["candles_03"],
        by_id["coins_lord"],
        by_id["teacups_lady"],
    ]

    assert validate_reading_claims("Число 3 повторяется и задаёт мотив.", selected)
    distribution = validate_distribution_claims(
        "В раскладе три Старших аркана и три придворные карты.", selected
    )
    assert any("заявлено 3 старших арканов" in item for item in distribution)
    assert any("заявлено 3 придворных карт" in item for item in distribution)
    assert any(
        "масти coins" in item
        for item in validate_distribution_claims("Две карты масти Монет.", selected)
    )
    assert any(
        "преобладании масти coins" in item
        for item in validate_distribution_claims("Преобладает масть Монет.", selected)
    )
    assert any(
        "преобладании Старших арканов" in item
        for item in validate_distribution_claims("Старшие арканы доминируют в раскладе.", selected)
    )
    assert any(
        "преобладании придворных карт" in item
        for item in validate_distribution_claims("Придворные карты преобладают.", selected)
    )


def test_suit_validator_catches_suit_as_subject_of_dominance_claim():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        by_id["candles_03"],
        by_id["coins_02"],
        by_id["teacups_04"],
        by_id["quills_06"],
        by_id["coins_08"],
    ]

    flags = validate_distribution_claims("Перья доминируют в раскладе.", selected)

    assert any("преобладании масти quills" in flag for flag in flags)


def test_distribution_validator_does_not_flag_explicit_absence_of_prevalence():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        by_id["candles_03"],
        by_id["coins_02"],
        by_id["teacups_04"],
        by_id["quills_06"],
        by_id["coins_08"],
    ]

    assert validate_distribution_claims("Перья не доминируют в раскладе.", selected) == []


def test_suit_validator_accepts_actual_count_and_rejects_false_suit_prevalence():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        by_id["coins_02"],
        by_id["coins_03"],
        by_id["coins_04"],
        by_id["candles_05"],
        by_id["teacups_06"],
    ]

    assert validate_distribution_claims("Три карты масти Монет.", selected) == []
    assert validate_distribution_claims("Преобладает масть Чаш.", selected)


@pytest.mark.parametrize(
    ("card_ids", "suit_label"),
    [
        (["candles_02", "candles_03", "candles_04"], "Подсвечников"),
        (["teacups_02", "teacups_03", "teacups_04"], "Чаш"),
        (["quills_02", "quills_03", "quills_04"], "Перьев"),
        (["coins_02", "coins_03", "coins_04"], "Монет"),
    ],
)
def test_suit_validator_resolves_each_supported_russian_suit_alias(card_ids, suit_label):
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [by_id[card_id] for card_id in card_ids]

    assert validate_distribution_claims(f"Три карты масти {suit_label}.", selected) == []


@pytest.mark.parametrize(
    ("count_word", "count"),
    [("одиннадцать", 11), ("двенадцать", 12), ("тринадцать", 13), ("четырнадцать", 14)],
)
def test_distribution_validator_parses_russian_counts_from_eleven_through_fourteen(
    count_word, count
):
    majors = [{"arcana": "major", "number": None, "rank": None} for _ in range(count - 1)]
    courts = [
        {"arcana": "minor", "number": None, "rank": "lord", "suit": "coins"}
        for _ in range(count - 1)
    ]
    coins = [{"arcana": "minor", "number": 2, "rank": None, "suit": "coins"} for _ in range(count)]

    assert validate_distribution_claims(f"В раскладе {count_word} Старших арканов.", majors)
    assert validate_distribution_claims(f"В раскладе {count_word} придворных карт.", courts)
    assert validate_distribution_claims(f"В раскладе {count_word} карт масти Монет.", coins) == []


def test_yes_no_position_requires_explicit_polarity_and_respects_neutral_card_signal():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_02_high_priestess", "reversed": False}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Итоговый перевес: да или нет?",
                "meaning": "Тон ответа определяется картой.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": "Карта говорит о необходимости наблюдать и собирать сведения.",
    }

    flags = validate_position_alignment([answer], facts)
    assert any("не дан ответ «да/нет»" in item for item in flags)
    answer["interpretation"] = "Ответ зависит от недостающих сведений; пока он неопределён."
    assert not any("категорично" in item for item in validate_position_alignment([answer], facts))


def test_yes_no_position_flags_polarity_that_conflicts_with_card_signal():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_00_fool", "reversed": False}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Итоговый перевес: да или нет?",
                "meaning": "Тон ответа определяется картой.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": "Скорее нет: карта указывает на осторожность.",
    }

    flags = validate_position_alignment([answer], facts)

    assert any("противоречит сигналу yes_no" in item for item in flags)


def test_reversed_yes_no_card_does_not_inherit_upright_polarity_as_a_fact():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_00_fool", "reversed": True}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Итоговый перевес: да или нет?",
                "meaning": "Тон ответа определяется картой.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": "Скорее нет: перевёрнутое значение требует осторожности.",
    }

    flags = validate_position_alignment([answer], facts)

    assert not any("противоречит сигналу yes_no" in item for item in flags)
    assert not any("категорично" in item for item in flags)


@pytest.mark.parametrize(
    "interpretation, expected_flag",
    [
        (
            "Перевёрнутая карта советует не спешить с подписанием договора.",
            "не дан ответ «да/нет»",
        ),
        ("Да. Скорее всего, договор потребует дополнительных усилий.", "ответ категоричен"),
        ("Зависит от условий договора; сначала проверьте обязательства сторон.", None),
        ("Пока неясно, насколько условия окажутся выполнимыми.", None),
    ],
)
def test_yes_no_requires_an_explicit_decision_not_only_advice(interpretation, expected_flag):
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "coins_07", "reversed": True}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Ответ",
                "meaning": "Тон ответа определяется картой: нейтральная = зависит от условий.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": interpretation,
    }

    flags = validate_position_alignment([answer], facts)

    assert any(expected_flag in item for item in flags) if expected_flag else flags == []


def test_yes_no_opposite_polarity_is_not_hidden_by_a_later_uncertainty_phrase():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_00_fool", "reversed": False}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Ответ",
                "meaning": "Тон ответа определяется картой.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": "Скорее нет. Хотя многое зависит от дальнейших обстоятельств.",
    }

    flags = validate_position_alignment([answer], facts)

    assert any("противоречит сигналу yes_no" in item for item in flags)


def test_position_alignment_checks_obstacle_help_and_goal_roles():
    positions = [
        {"n": 1, "id": "position_1", "title": "Препятствие", "meaning": "Что мешает"},
        {"n": 2, "id": "position_2", "title": "Помощь", "meaning": "Что помогает"},
        {"n": 3, "id": "position_3", "title": "Цель", "meaning": "К чему вы стремитесь"},
    ]
    draws = [
        {"position_n": 1, "card_id": "candles_05", "reversed": False},
        {"position_n": 2, "card_id": "coins_lord", "reversed": False},
        {"position_n": 3, "card_id": "maj_01_magician", "reversed": False},
    ]
    facts = build_reading_facts(draws, positions=positions)
    answers = [
        {
            "position_id": item["position_id"],
            "position_fit": "fit",
            "interpretation": "Общее описание карты.",
        }
        for item in facts["positions"]
    ]

    flags = validate_position_alignment(answers, facts)
    assert any("не названо конкретное препятствие" in item for item in flags)
    assert any("не назван конкретный ресурс" in item for item in flags)
    assert any("не раскрывает цель или направление" in item for item in flags)


def test_connection_contract_does_not_become_a_goal_position_from_its_negation():
    facts = {
        "positions": [
            {
                "position_id": "connection",
                "position_title": "Что вас связывает",
                "position_focus": (
                    "Общее, на чём держится связь. Не утверждай взаимность, общую цель, "
                    "интерес или договорённость как факт."
                ),
                "orientation": "upright",
            }
        ]
    }
    answer = {
        "position_id": "connection",
        "position_fit": "fit",
        "interpretation": (
            "Возможная общая тема — совместный выбор направления общения и планирование "
            "следующих шагов. Это стоит сверить с реальным диалогом."
        ),
    }

    flags = validate_position_alignment([answer], facts)

    assert not any("не раскрывает цель или направление" in item for item in flags)


def test_help_position_accepts_constructive_step_when_card_has_only_risks():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "teacups_lord", "reversed": True}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Что помогает",
                "meaning": "Ресурсы, навыки, поддержка.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": (
            "Чтобы нейтрализовать риск потери самостоятельности, стоит замечать чужое "
            "влияние, не подавлять чувства и самостоятельно принимать решения."
        ),
    }

    flags = validate_position_alignment([answer], facts)

    assert not any("не назван конкретный ресурс" in item for item in flags)


def test_help_position_accepts_action_to_resist_negative_card_influence():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "teacups_lord", "reversed": True}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Что помогает",
                "meaning": "Ресурсы, навыки, поддержка.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": (
            "Вам стоит сознательно не поддаваться чужому влиянию, не подавлять чувства, "
            "чтобы сохранить свою позицию."
        ),
    }

    flags = validate_position_alignment([answer], facts)

    assert not any("не назван конкретный ресурс" in item for item in flags)


def test_help_position_accepts_constructive_action_for_conflict_card():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "quills_05", "reversed": False}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Что помогает",
                "meaning": "Ресурсы, навыки, поддержка.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": (
            "Конфликт и победа любой ценой могут мешать конструктивному диалогу. "
            "Полезно заранее договориться о честных правилах обсуждения и искать "
            "решение без унижения чьей-либо позиции."
        ),
    }

    assert validate_position_contract_conflicts([answer], facts) == []
    assert validate_person_state_qualification([answer], facts) == []


def test_position_alignment_does_not_treat_what_pleases_as_a_help_resource_position():
    positions = [
        {
            "n": 1,
            "id": "position_1",
            "title": "Что порадует?",
            "meaning": "Благоприятная тема, поддержка или то, что может принести удовлетворение.",
        }
    ]
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_08_strength", "reversed": True}],
        positions=positions,
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "tension",
        "interpretation": "Карта указывает на внутреннюю усталость и сомнения.",
    }

    flags = validate_position_alignment([answer], facts)

    assert not any("не назван конкретный ресурс" in item for item in flags)


def test_what_pleases_rejects_negative_only_reading_even_when_model_reports_fit():
    positions = [
        {
            "n": 1,
            "id": "position_1",
            "title": "Что порадует?",
            "meaning": "Благоприятная тема, поддержка или то, что может принести удовлетворение.",
        }
    ]
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_08_strength", "reversed": True}],
        positions=positions,
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": "Карта указывает на внутреннюю усталость и сомнения.",
    }

    flags = validate_position_alignment([answer], facts)

    assert any("описывает только трудность" in item for item in flags)


def test_what_pleases_accepts_constructive_benefit_from_reversed_strength():
    positions = [
        {
            "n": 1,
            "id": "position_1",
            "title": "Что порадует?",
            "meaning": "Благоприятная тема, поддержка или то, что может принести удовлетворение.",
        }
    ]
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_08_strength", "reversed": True}],
        positions=positions,
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": (
            "Порадовать может возможность признать усталость, снизить нагрузку "
            "и постепенно восстановить силы."
        ),
    }

    assert validate_position_alignment([answer], facts) == []


def test_position_alignment_does_not_confuse_foundation_with_help_but_checks_separation():
    positions = [
        {
            "n": 1,
            "id": "position_1",
            "title": "Снизу: основание / подсознание",
            "meaning": "Что лежит в основе ситуации и какие скрытые ресурсы влияют на неё.",
        },
        {
            "n": 2,
            "id": "position_2",
            "title": "Что вас разделяет",
            "meaning": "Главная помеха между сторонами.",
        },
    ]
    facts = build_reading_facts(
        [
            {"position_n": 1, "card_id": "coins_03", "reversed": False},
            {"position_n": 2, "card_id": "candles_05", "reversed": False},
        ],
        positions=positions,
    )
    answers = [
        {
            "position_id": item["position_id"],
            "position_fit": "fit",
            "interpretation": "Карта показывает отдельный аспект ситуации.",
        }
        for item in facts["positions"]
    ]

    flags = validate_position_alignment(answers, facts)

    assert not any("Снизу: основание" in item and "ресурс" in item for item in flags)
    assert any("Что вас разделяет" in item and "препятствие" in item for item in flags)


def test_separation_position_accepts_an_explicit_statement_that_no_conflict_is_visible():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "teacups_lady", "reversed": False}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Что вас разделяет",
                "meaning": "Препятствия и расхождения.",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "fit",
        "interpretation": (
            "Различие в потребности в эмоциональной безопасности заметно, "
            "но явного конфликта или серьёзных разногласий нет."
        ),
    }

    assert validate_position_alignment([answer], facts) == []


def test_position_fit_tension_is_suppressed_when_reversed_card_explains_obstacle():
    positions = [
        {"n": 1, "id": "position_1", "title": "Препятствие", "meaning": "Что мешает"},
    ]
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "teacups_09", "reversed": True}],
        positions=positions,
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "tension",
        "interpretation": (
            "Препятствие — поверхностное удовлетворение и завышенные ожидания: "
            "желаемое может не принести радости."
        ),
    }

    flags = validate_position_alignment([answer], facts)

    assert flags == []


def test_hidden_resources_in_foundation_meaning_do_not_turn_it_into_a_help_position():
    focus = _position_reading_focus(
        "Снизу: основание / подсознание",
        "Скрытые мотивы и ресурсы, которые влияют на ситуацию.",
    )

    assert "Назови конкретный ресурс или поддержку" not in focus


def test_obstacle_focus_does_not_instruct_writer_to_deny_obstacle_for_positive_cards():
    focus = _position_reading_focus(
        "Что мешает?",
        "Ясность, успех и тепло: ситуация становится понятной и светлой.",
    )

    assert "теневая сторона, избыток или перекос" in focus
    assert "отсутствие серьёзной помехи" not in focus


def test_hidden_opportunity_focus_requires_a_constructive_opportunity_not_an_obstacle():
    focus = _position_reading_focus(
        "Скрытая возможность",
        "Нетерпение и пустые усилия; нужно пересмотреть стратегию.",
    )

    assert "конструктивную возможность" in focus
    assert "описание препятствия" in focus


def test_connection_focus_requires_a_qualified_shared_theme_not_one_persons_private_problem():
    focus = _position_reading_focus(
        "Что вас связывает",
        "Страх и внутренние ограничения мешают увидеть путь.",
    )

    assert "возможная общая тема —" in focus.casefold()
    assert "не утверждай взаимность" in focus.casefold()
    assert "проблемой только одного человека" in focus
    assert "не называй это тем, что вас объединяет" in focus
    assert "position_fit=unclear" in focus


def test_basis_and_environment_focus_preserve_their_celtic_cross_roles():
    basis = _position_reading_focus("Основа", "Фундамент ситуации.")
    environment = _position_reading_focus("Окружение", "Люди и обстоятельства вокруг.")

    assert "в хронологическое прошлое" in basis
    assert "качество окружения на самого пользователя" in environment


def test_month_position_does_not_require_a_lexical_role_marker():
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_11_justice", "reversed": True}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Месяц 3",
                "meaning": "Тема третьего месяца годового цикла.",
            }
        ],
    )
    month_focus = _position_reading_focus("Месяц 3", "Тема третьего месяца годового цикла.")
    assert "символическую тенденцию" in month_focus
    assert "встречу, новость, приглашение" in month_focus
    assert "состояние или тенденцию этого месяца" in facts["positions"][0]["response_contract"]
    answer = {
        "position_id": "position_1",
        "position_fit": "tension",
        "interpretation": (
            "Возможно возникнут ситуации с неравными условиями или уклонением от ответственности."
        ),
    }

    assert validate_position_alignment([answer], facts) == []


def test_goal_and_advice_roles_accept_natural_language_without_literal_role_words():
    positions = [
        {
            "n": 1,
            "id": "position_1",
            "title": "Цель / лучший исход",
            "meaning": "К чему стоит стремиться.",
        },
        {
            "n": 2,
            "id": "position_2",
            "title": "Совет",
            "meaning": "Что делать или каким подходом пользоваться.",
        },
    ]
    facts = build_reading_facts(
        [
            {"position_n": 1, "card_id": "coins_02", "reversed": False},
            {"position_n": 2, "card_id": "maj_17_star", "reversed": True},
        ],
        positions=positions,
    )
    answers = [
        {
            "position_id": "position_1",
            "position_fit": "fit",
            "interpretation": "К лучшему исходу стоит стремиться через баланс ресурсов и гибкость.",
        },
        {
            "position_id": "position_2",
            "position_fit": "unclear",
            "interpretation": (
                "Сейчас уместно взять паузу для восстановления сил и пересмотра надежд."
            ),
        },
    ]

    flags = validate_position_alignment(answers, facts)

    assert flags == []


@pytest.mark.parametrize(
    "interpretation",
    [
        "Напряжение возникает из-за завышенных ожиданий и временных задержек.",
        "Карта помогает через поддержку близких и возможность договориться.",
    ],
)
def test_crossing_position_accepts_either_a_grounded_obstacle_or_help(interpretation):
    facts = build_reading_facts(
        [{"position_n": 1, "card_id": "maj_19_sun", "reversed": True}],
        positions=[
            {
                "n": 1,
                "id": "position_1",
                "title": "Пересечение",
                "meaning": "Что вызывает или усложняет ситуацию (помощь или помеха).",
            }
        ],
    )
    answer = {
        "position_id": "position_1",
        "position_fit": "tension",
        "interpretation": interpretation,
    }

    assert validate_position_alignment([answer], facts) == []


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
    result = resolve_spread_positions("career_5")[4]["reading_focus"]
    past = resolve_spread_positions("three_ppf")[0]["reading_focus"]
    connection = resolve_spread_positions("relationship_7")[2]["reading_focus"]
    partner = resolve_spread_positions("relationship_7")[1]["reading_focus"]
    custom_month = _position_reading_focus("Март", "Основная тема месяца.")
    single_yes_no = resolve_spread_positions("yes_no_1")[0]["reading_focus"]
    assert "без домысла" in obstacle.lower()
    assert "yes_no" in yes_no
    assert "ресурс" in helps
    assert "одно конкретное действие" in helps
    assert "замечать чужое влияние" not in helps
    assert "принимать решение самостоятельно" not in helps
    assert "практический подход" not in result
    assert "предшествующий опыт" not in past
    assert "символическая тема прошлого —" in past.casefold()
    assert "возможная общая тема —" in connection.casefold()
    assert "не утверждай взаимность" in connection.casefold()
    assert "возможная общая тема —" in connection.casefold()
    assert "не пиши «вас связывает»" in connection.casefold()
    assert "возможную тему для сверки" in partner
    assert "возможно, карта описывает" in partner.casefold()
    assert "состояние месяца" in custom_month
    assert "полю yes_no" in single_yes_no


def test_position_response_contract_defines_the_direct_answer_type():
    help_contract = _position_response_contract("Что помогает")
    assert "ресурс" in help_contract
    assert "конструктивный шаг" in help_contract
    assert "не представляй саму слабость как ресурс" in help_contract
    assert "источник дистанции" in _position_response_contract("Что вас разделяет")
    connection_contract = _position_response_contract("Что вас связывает")
    assert "возможная общая тема —" in connection_contract.casefold()
    assert "не утверждай взаимность" in connection_contract.casefold()
    assert "не подменяй её страхом" in connection_contract
    assert "position_fit=unclear" in connection_contract
    assert "НЕ начинай с «Возможная общая тема»" in connection_contract
    assert "реальную общую точку" not in connection_contract
    assert "возможная общая тема —" in connection_contract.casefold()
    assert "конструктивную возможность" in _position_response_contract("Скрытая возможность")
    assert "теневую сторону" in _position_response_contract("Что мешает")
    assert "фундаментальное условие" in _position_response_contract("Основа")
    assert "внешних людей и обстоятельств" in _position_response_contract("Окружение")
    assert "состояние или тенденцию этого месяца" in _position_response_contract("Март")
    assert "практический шаг" in _position_response_contract("Совет")
    result_contract = _position_response_contract("Результат")
    assert "вероятную тенденцию" in result_contract
    assert "практический шаг" not in result_contract
    past_contract = _position_response_contract("Прошлое пары")
    assert "символическая тема прошлого —" in past_contract.casefold()
    assert "не реконструируй реальные эпизоды" in past_contract
    assert "предшествующий контекст или опыт" not in past_contract
    partner_contract = _position_response_contract("Партнёр")
    assert "возможную тему чувств" in partner_contract
    assert "не утверждая их как факт" in partner_contract
    current_contract = _position_response_contract("Где вы сейчас")
    assert "возможная тема текущего положения —" in current_contract.casefold()
    assert "возможно, карта описывает" in partner_contract.casefold()
    separation_contract = _position_response_contract("Что вас разделяет")
    assert "возможный источник дистанции —" in separation_contract.casefold()


def test_connection_uncertainty_fallback_does_not_invent_shared_ground():
    from app.services.structured_reading import _connection_uncertainty_fallback

    result = _connection_uncertainty_fallback(
        "Ограничения во многом внутренние; путь есть, но страх мешает его увидеть."
    )

    assert "страх мешает его увидеть" in result
    assert "не даёт достаточной опоры" in result
    assert "тем, что вас объединяет" in result
    assert "Возможная общая тема" not in result


def test_monthly_contract_anchors_learning_question_without_inventing_card_content():
    contract = _monthly_question_contract(
        "Как может меняться мой подход к обучению в течение года?"
    )

    assert "в каждом месяце явно свяжи тему карты с учебным процессом" in contract.casefold()
    assert "с учебным процессом" in contract
    assert "только аспект, который поддержан значением карты" in contract
    assert "обозначь это ограничение" in contract
    assert _monthly_question_contract("Как изменится моя работа?") == ""


def test_monthly_question_alignment_flags_generic_months_but_accepts_learning_anchor():
    facts = {
        "question": "Как может меняться мой подход к обучению в течение года?",
        "positions": [
            {
                "position_id": "month_1",
                "position_title": "Месяц 1",
                "position_focus": "Месяц 1. Основная тема и подсказка на месяц.",
            },
            {
                "position_id": "month_2",
                "position_title": "Февраль",
                "position_focus": "Февраль. Основная тема и подсказка на месяц.",
            },
        ],
    }
    answers = [
        {
            "position_id": "month_1",
            "interpretation": "Тема месяца — внутренняя стойкость и терпение.",
        },
        {
            "position_id": "month_2",
            "interpretation": "В освоении материала помогает командная практика и обратная связь.",
        },
    ]

    issues = validate_monthly_question_alignment(answers, facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "month_1"


def test_structured_position_composes_core_claim_and_position_answer():
    position = StructuredPosition(
        position_id="position_1",
        card_id="coins_01",
        orientation="upright",
        core_claim="практическая опора и устойчивость",
        position_answer=(
            "В вопросе о работе это указывает на возможность опереться на конкретные навыки. "
            "Такой подход помогает оценить доступные ресурсы без поспешных выводов."
        ),
        position_fit="fit",
    )
    assert position.interpretation == (
        "**практическая опора и устойчивость** "
        "В вопросе о работе это указывает на возможность опереться на конкретные навыки. "
        "Такой подход помогает оценить доступные ресурсы без поспешных выводов."
    )


def test_structured_position_migrates_legacy_interpretation_to_position_answer():
    legacy_text = (
        "Символическая тема прошлого — разлад или выбор под влиянием страха. "
        "Это состояние могло повлиять на нынешнюю ситуацию."
    )
    position = StructuredPosition.model_validate(
        {
            "position_id": "position_1",
            "card_id": "maj_06_lovers",
            "orientation": "upright",
            "interpretation": legacy_text,
            "position_fit": "fit",
        }
    )

    assert position.position_answer == legacy_text
    assert position.interpretation == legacy_text


def test_structured_reading_composes_synthesis_from_independent_themes():
    reading = StructuredReading(
        positions=[
            StructuredPosition(
                position_id="position_1",
                card_id="coins_01",
                orientation="upright",
                core_claim="практическая устойчивость",
                position_answer=(
                    "Карта описывает доступную практическую опору в ситуации. "
                    "Она помогает сосредоточиться на том, что уже можно применить."
                ),
                position_fit="fit",
            ),
            StructuredPosition(
                position_id="position_2",
                card_id="coins_02",
                orientation="upright",
                core_claim="внутренняя собранность",
                position_answer=(
                    "Карта указывает на способность сохранять внимание. "
                    "Это поддерживает спокойный и последовательный подход."
                ),
                position_fit="fit",
            ),
        ],
        synthesis_positions=["position_1", "position_2"],
        advice="Сопоставьте доступные факты.",
    )
    assert reading.synthesis == (
        "В раскладе одновременно заметны темы «практическая устойчивость» и "
        "«внутренняя собранность». Их стоит рассматривать как самостоятельные стороны "
        "вопроса и сверять с реальными обстоятельствами."
    )


def test_neutral_synthesis_uses_question_and_position_titles_when_replacing_story():
    reading = StructuredReading(
        positions=[
            StructuredPosition(
                position_id="position_1",
                card_id="maj_06_lovers",
                orientation="reversed",
                core_claim="разлад и неверный выбор",
                position_answer="Символическая тема прошлого — разлад и колебания.",
                position_fit="fit",
            ),
            StructuredPosition(
                position_id="position_2",
                card_id="candles_03",
                orientation="reversed",
                core_claim="задержки и разочарование в плане",
                position_answer="Планы могут буксовать из-за неверных расчётов.",
                position_fit="fit",
            ),
        ],
        synthesis_positions=["position_1", "position_2"],
        synthesis="Исходный причинный сюжет.",
        advice="Перепроверьте условия перед разговором.",
    )

    result = reading.neutral_synthesis(
        {
            "question": "Что важно учесть перед разговором?",
            "positions": [
                {"position_id": "position_1", "position_title": "Прошлое"},
                {"position_id": "position_2", "position_title": "Настоящее"},
            ],
        }
    )

    assert "перед разговором" in result
    assert "«Прошлое» — разлад и неверный выбор" in result
    assert "«Настоящее» — задержки и разочарование в плане" in result
    assert "одна не доказывает причину другой" in result


def test_neutral_synthesis_uses_temporal_roles_instead_of_a_flat_card_list():
    reading = StructuredReading(
        positions=[
            StructuredPosition(
                position_id="past",
                card_id="coins_08",
                orientation="reversed",
                core_claim="рутина и незавершённость",
                position_answer="Тема прошлого — рутина и незавершённость.",
                position_fit="fit",
            ),
            StructuredPosition(
                position_id="present",
                card_id="maj_08_strength",
                orientation="upright",
                core_claim="мужество и мягкая сила",
                position_answer="Сейчас важны мужество и мягкая сила.",
                position_fit="fit",
            ),
            StructuredPosition(
                position_id="future",
                card_id="candles_08",
                orientation="upright",
                core_claim="ускорение и новости",
                position_answer="Дальше возможны ускорение и новости.",
                position_fit="fit",
            ),
        ],
        synthesis_positions=["past", "present", "future"],
        synthesis="Исходный причинный сюжет.",
        advice="Определите один посильный шаг.",
    )

    result = reading.neutral_synthesis(
        {
            "question": "Как изменится мой творческий процесс после перерыва?",
            "positions": [
                {"position_id": "past", "position_title": "Прошлое"},
                {"position_id": "present", "position_title": "Настоящее"},
                {"position_id": "future", "position_title": "Будущее"},
            ],
        }
    )

    assert "временная линия даёт три ориентира" in result
    assert "в прошлом" not in result
    assert "прошлый опыт, текущее положение и возможную тенденцию" in result
    assert validate_synthesis_causal_overreach(result) == []


def test_neutral_synthesis_labels_yearly_months_as_observation_themes():
    reading = StructuredReading(
        positions=[
            StructuredPosition(
                position_id="month_1",
                card_id="coins_09",
                orientation="reversed",
                core_claim="зависимость и показная роскошь",
                position_answer="Тема января — зависимость и показная роскошь.",
                position_fit="fit",
            ),
            StructuredPosition(
                position_id="month_7",
                card_id="wands_10",
                orientation="upright",
                core_claim="перегрузка и потеря баланса",
                position_answer="Тема июля — перегрузка и потеря баланса.",
                position_fit="fit",
            ),
            StructuredPosition(
                position_id="year",
                card_id="maj_20_judgement",
                orientation="upright",
                core_claim="прояснение и разумный выбор",
                position_answer="Тема года — прояснение и разумный выбор.",
                position_fit="fit",
            ),
        ],
        synthesis_positions=["month_1", "month_7", "year"],
        synthesis="Исходный причинный сюжет.",
        advice="Наблюдайте за привычками.",
    )

    result = reading.neutral_synthesis(
        {
            "question": "Какие привычки стоит постепенно пересмотреть в течение года?",
            "positions": [
                {"position_id": "month_1", "position_title": "Месяц 1"},
                {"position_id": "month_7", "position_title": "Месяц 7"},
                {"position_id": "year", "position_title": "Тема года"},
            ],
        }
    )

    assert "Годовой обзор" in result
    assert "темы для наблюдения в соответствующие периоды" in result
    assert validate_synthesis_causal_overreach(result) == []


def test_neutral_synthesis_avoids_causal_words_in_question_and_position_titles():
    reading = StructuredReading(
        positions=[
            StructuredPosition(
                position_id="help",
                card_id="teacups_lord",
                orientation="reversed",
                core_claim="самостоятельность и эмоциональная ясность",
                position_answer="Полезно принимать решения самостоятельно.",
                position_fit="fit",
            ),
            StructuredPosition(
                position_id="opportunity",
                card_id="coins_06",
                orientation="upright",
                core_claim="щедрость и справедливый обмен",
                position_answer="Справедливый обмен поддерживает взаимодействие.",
                position_fit="fit",
            ),
        ],
        synthesis_positions=["help", "opportunity"],
        synthesis="Исходный причинный сюжет.",
        advice="Обсудите распределение задач.",
    )

    result = reading.neutral_synthesis(
        {
            "question": "Что поможет наладить взаимодействие в небольшой команде?",
            "positions": [
                {"position_id": "help", "position_title": "Что помогает"},
                {"position_id": "opportunity", "position_title": "Скрытая возможность"},
            ],
        }
    )

    assert "взаимодействие в небольшой команде" in result
    assert "«Опора» — самостоятельность и эмоциональная ясность" in result
    assert validate_synthesis_causal_overreach(result) == []


def test_structured_reading_preserves_writer_authored_synthesis():
    reading = StructuredReading(
        positions=[
            StructuredPosition(
                position_id="past",
                card_id="coins_08",
                orientation="reversed",
                core_claim="рутина и незавершённость",
                position_answer=(
                    "Работа над навыком могла превратиться в повторение без заметного роста."
                ),
                position_fit="fit",
            ),
            StructuredPosition(
                position_id="future",
                card_id="candles_08",
                orientation="upright",
                core_claim="ускорение и новости",
                position_answer=(
                    "Дальше возможен более быстрый темп и необходимость быстро "
                    "отвечать на изменения."
                ),
                position_fit="fit",
            ),
        ],
        synthesis_positions=["past", "future"],
        synthesis=(
            "После периода повторяющейся работы расклад допускает более быстрый темп "
            "и новые задачи. Сейчас полезнее подготовить рабочий процесс, чем пытаться "
            "заранее угадать конкретные события."
        ),
        advice="Заранее определите, какие задачи можно упростить.",
    )

    assert reading.synthesis.startswith("После периода повторяющейся работы")
    assert "соседствуют темы" not in reading.synthesis


def test_synthesis_causal_overreach_blocks_cross_position_storytelling():
    issue = validate_synthesis_causal_overreach(
        "Прошлое с разладом привело к нынешней задержке, а стойкость позволит выйти из неё."
    )
    assert len(issue) == 1
    assert "неподтверждённую причинную" in issue[0]["reason"]
    for text in (
        "Внутренняя стойкость помогает сдерживать импульсы, а затем события ускоряются.",
        "Сомнения провоцируют сопротивление завершению старого этапа.",
        "Текущая стабильность позволяет начать проект, а итогом станет ясная система.",
        "Решительность способна преодолеть эти барьеры и дать качественный итог.",
        "Прошлое застоя готовит почву для будущего ускорения.",
        "Надежды на стабильность находятся под влиянием застревания в прошлом.",
        "В перспективе видится путь к уверенности через личный пример.",
        "Без пересмотра стратегии вдохновение может быстро угаснуть.",
        "Сомнения перерастают в недоверие и мешают увидеть реальные возможности.",
        "Прошлые сомнения влияют на нынешние расчёты.",
        "В начале года возможны сомнения, за которыми последует пересмотр планов.",
        "Прошлые колебания создают риск будущего срыва.",
        "Внутренняя стойкость может проявиться через ускорение темпа работы.",
        (
            "В перспективе возможен момент подведения итогов, открывающий шанс начать общение "
            "с чистого листа."
        ),
        "Возможность построить взаимодействие через справедливый обмен ресурсами.",
        "Взаимодействие может улучшиться, если вы начнёте строить отношения на честном обмене.",
        "Умеренность предлагает путь через спокойное смешение противоположностей.",
        "Текущая усталость усугубляется податливостью чужому влиянию.",
        "Прошлый опыт сейчас проявляется как неуверенность в собственных решениях.",
        "Если не учесть риски, возможно развитие ситуации через нетерпение.",
        "Умеренность предлагает путь к балансу через спокойное смешение противоположностей.",
        "Ситуацию можно изменить через установление новых границ.",
    ):
        assert validate_synthesis_causal_overreach(text)


def test_synthesis_causal_overreach_accepts_grounded_thematic_contrast():
    assert (
        validate_synthesis_causal_overreach(
            "В раскладе сталкиваются стремление к устойчивости и желание перемен. "
            "Обе темы важны для выбора дальнейшего направления."
        )
        == []
    )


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
        assert item["properties"]["position_answer"]["minLength"] == 45
        assert item["properties"]["position_answer"]["maxLength"] == 260
        assert "core_claim" not in item["properties"]
        assert "nuance" not in item["properties"]
        assert "interpretation" not in item["properties"]
        assert "position_reason" not in item["properties"]
        assert "ending_target" not in item["properties"]
    assert "uncertainties" not in schema["properties"]
    assert "synthesis" in schema["required"]
    assert schema["properties"]["synthesis"]["minLength"] == 45
    assert schema["properties"]["synthesis"]["maxLength"] == _field_budgets()["synthesis_schema"]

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
    assert budgets["interpretation_schema"] == 650
    assert budgets["synthesis_schema"] == 850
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
                    "interpretation": "**Смысл важен** и не должен ломать HTML <теги>.",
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
    assert "<b>Смысл важен</b>" in html
    assert "&lt;теги&gt;" in html
    assert "**" not in plain
    assert "На карте &lt;дом&gt; &amp; сад." in html
    assert "Подпись &lt;ok&gt;" in html
    assert "<script>" not in html


def test_renderer_does_not_duplicate_default_disclaimer_as_signature():
    reading = StructuredReading.model_validate(
        {
            "positions": [
                {
                    "position_id": "position_1",
                    "card_id": "candles_01",
                    "orientation": "upright",
                    "interpretation": "Короткая трактовка.",
                    "position_fit": "fit",
                }
            ],
            "synthesis": "Краткий вывод.",
            "advice": "Практический совет.",
            "uncertainties": [],
        }
    )
    facts = {
        "spread_title": "Проверка",
        "positions": [
            {
                "position_id": "position_1",
                "position_n": 1,
                "position_title": "Позиция",
                "card_name": "Туз",
                "orientation": "upright",
            }
        ],
        "background": [],
    }

    plain, chunks = render_reading(
        reading,
        facts,
        signature="Расклад — повод для размышления, а не прогноз",
    )

    assert plain.count("Расклад — повод для размышления, а не прогноз") == 1
    assert "\nРасклад — повод для размышления, а не прогноз" not in "\n".join(chunks)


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


def test_manual_text_allows_only_names_supported_by_drawn_card_attributions():
    from app.services.reading_facts_reference import supported_names_for_cards

    allowed = supported_names_for_cards(["maj_08_strength", "maj_10_wheel_of_fortune"])
    previous = []

    result = validate_manual_text(
        "На карте: Фанни Прайс и Генри Крофорд («Мэнсфилд-парк»). "
        "Танец («Эмма»). Дарси здесь не изображён.",
        2500,
        previous,
        allowed_names=allowed,
    )

    blocked_names = [flag["detail"] for flag in result if flag["code"] == "unsupported_name"]
    assert blocked_names == ["Дарси"]


def test_manual_text_still_blocks_austen_names_not_supported_by_drawn_cards():
    from app.services.reading_facts_reference import supported_names_for_cards

    allowed = supported_names_for_cards(["maj_08_strength"])
    result = validate_manual_text(
        "Элизабет Беннет принимает решение.", 2500, [], allowed_names=allowed
    )

    assert any(flag["code"] == "unsupported_name" for flag in result)


def test_manual_text_edit_cannot_clear_field_length_blocker_by_shortening_other_text():
    previous = [
        {
            "severity": "blocker",
            "code": "too_long",
            "where": "position_situation",
            "detail": "620 > 500",
            "message": "Поле ситуации превышает лимит.",
        }
    ]

    result = validate_manual_text(
        "Сокращённый общий текст " + "y" * 1400,
        2500,
        previous,
        previous_text="x" * 2000,
    )

    assert result == previous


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


def test_critic_filter_keeps_neutral_paraphrases_but_not_causal_claims():
    meaning = "События ускоряются: новости, поездки, быстрые решения; важно успевать за темпом."
    assert _is_supported_parallel_phrase(
        "появятся новости и среди возможных проявлений — быстрые решения", meaning
    )
    assert not _is_supported_parallel_phrase(
        "новости приведут к необходимости быстрых решений", meaning
    )
    assert not _is_supported_parallel_phrase("появятся новые идеи", meaning)
    assert not _is_supported_parallel_phrase(
        "вспыльчивость, когда начатое бросается на полпути",
        "Нетерпение и вспыльчивость; начатое бросается на полпути.",
    )


def test_position_causal_validator_blocks_unsupported_links_but_allows_card_meaning():
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Прошлое",
                "meaning": (
                    "Внутренний или внешний разлад; выбор из страха либо под чужим влиянием."
                ),
            },
            {
                "position_id": "present",
                "position_title": "Настоящее",
                "meaning": (
                    "Планы буксуют, ожидаемое не приходит вовремя; стоит пересмотреть расчёты."
                ),
            },
            {
                "position_id": "future",
                "position_title": "Будущее",
                "meaning": "Нетерпение и вспыльчивость; начатое бросается на полпути.",
            },
            {
                "position_id": "perfectionism",
                "position_title": "Контекст",
                "meaning": "Работа превращается в рутину; перфекционизм мешает закончить.",
            },
            {
                "position_id": "arrogance",
                "position_title": "Риск",
                "meaning": "Признание не приходит или успех оказывается показным; риск зазнайства.",
            },
            {
                "position_id": "death_reversed",
                "position_title": "Будущее",
                "meaning": (
                    "Цепляние за отжившее; кризис затягивается, "
                    "потому что от старого не отказываются."
                ),
            },
            {
                "position_id": "missed_offers",
                "position_title": "Где вы сейчас",
                "meaning": (
                    "Эмоциональная усталость и апатия; человек не замечает то, что ему предлагают."
                ),
            },
        ]
    }
    answers = [
        {
            "position_id": "past",
            "interpretation": "Выбор из страха уже привёл к нынешнему разладу.",
        },
        {
            "position_id": "present",
            "interpretation": "Планы буксуют из-за задержек и недостатка расчётов.",
        },
        {
            "position_id": "future",
            "interpretation": "Вспыльчивость приведёт к тому, что начатое бросят на полпути.",
        },
        {
            "position_id": "perfectionism",
            "interpretation": "Работа выполняется кое-как из-за перфекционизма.",
        },
        {
            "position_id": "arrogance",
            "interpretation": "Самолюбие мешает увидеть реальную картину успеха.",
        },
        {
            "position_id": "death_reversed",
            "interpretation": (
                "Если вы продолжите цепляться за старые подходы, кризис может затянуться."
            ),
        },
        {
            "position_id": "missed_offers",
            "interpretation": (
                "Эмоциональная усталость и апатия мешают заметить предложения от коллег."
            ),
        },
    ]
    issues = validate_position_causal_claims(answers, facts)
    assert {item["position_id"] for item in issues} == {
        "past",
        "present",
        "future",
        "arrogance",
    }


@pytest.mark.parametrize(
    "interpretation",
    [
        "Стоит проверить, не мешает ли желание стабильности открытому обмену.",
        "Обсудите, насколько стремление к порядку не мешает живому диалогу.",
    ],
)
def test_position_causal_validator_ignores_negative_questions_about_possible_obstacles(
    interpretation,
):
    facts = {
        "positions": [
            {
                "position_id": "partner",
                "position_title": "Партнёр",
                "meaning": "Стабильность, порядок и стремление сохранить достигнутое.",
            }
        ]
    }

    assert (
        validate_position_causal_claims(
            [{"position_id": "partner", "interpretation": interpretation}], facts
        )
        == []
    )


def test_pipeline_keeps_causal_synthesis_as_diagnostic_only(monkeypatch):
    draws = sample_draws()
    response = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    f"Позиция {position['n']}: значение карты важно для вопроса. "
                    "Дополнительно карта раскрывает отдельный нюанс этой темы."
                ),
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
    assert result["calls"] == 1
    assert len(calls) == 1
    assert result["structured"]["synthesis"] == "Тревога приведёт к отказу от плана."
    assert not any(item["code"] == "synthesis_causality" for item in result["flag_details"])


def test_pipeline_does_not_make_second_call_for_schema_length_cap(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    f"В этой позиции карта описывает отдельный аспект вопроса "
                    f"номер {position['n']}. Дополнительно она указывает на важный нюанс "
                    "этой темы без категоричного прогноза."
                ),
                "position_fit": "fit",
                "position_reason": "Значение карты отвечает смыслу этой позиции.",
                "ending_target": "",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis_positions": ["situation", "influences"],
        "advice": "А" * 400,
        "uncertainties": [],
    }
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append(schema)
        if len(calls) == 1:
            return json.dumps(initial, ensure_ascii=False)
        assert schema["required"] == ["advice"]
        assert schema["properties"]["advice"]["maxLength"] == 400
        return json.dumps(
            {
                "advice": "Сопоставьте доступные факты и выберите один последовательный шаг.",
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {"question": "Как разобраться в ситуации?", "draws": draws, "deck": "jane_austen"}
    )
    assert result["calls"] == 1
    assert len(calls) == 1
    assert result["structured"]["synthesis"].startswith("В раскладе выделяются")
    assert (
        result["structured"]["advice"]
        != "Сопоставьте доступные факты и выберите один последовательный шаг."
    )
    assert result.get("repair_trace", []) == []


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
                "interpretation": (
                    "Карта показывает отдельный аспект ситуации. "
                    "Дополнительно она помогает точнее рассмотреть этот вопрос."
                ),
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
                "interpretation": (
                    f"Интерпретация позиции {position['n']}. "
                    "Второе предложение раскрывает её значение для вопроса."
                ),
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
                        "interpretation": "x" * 701,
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


def test_what_ends_focus_does_not_trigger_goal_position_false_positive():
    draws = [
        {"position_n": 1, "card_id": "maj_21_world", "reversed": False},
        {"position_n": 2, "card_id": "quills_02", "reversed": False},
        {"position_n": 3, "card_id": "maj_04_emperor", "reversed": True},
        {"position_n": 4, "card_id": "quills_03", "reversed": False},
        {"position_n": 5, "card_id": "maj_14_temperance", "reversed": True},
        {"position_n": 6, "card_id": "quills_08", "reversed": True},
    ]
    facts = build_reading_facts(draws, positions=WHAT_WILL_HAPPEN_DAY_POSITIONS)
    answers = [
        {
            "position_id": item["position_id"],
            "position_fit": "fit",
            "interpretation": (
                "Заканчивается ощущение скованности и ограничений. "
                "Появляется возможность взглянуть на обстоятельства иначе."
                if item["position_id"] == "what_ends"
                else "Карта раскрывает тему своей позиции."
            ),
        }
        for item in facts["positions"]
    ]

    flags = validate_position_alignment(answers, facts)

    assert not any("Что закончится?" in flag for flag in flags)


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


def test_position_completeness_rejects_bare_bold_thesis_before_rendering():
    assert validate_position_completeness("**пауза и смена угла зрения**")
    assert validate_position_completeness("**пауза и смена угла зрения**.")
    assert (
        validate_position_completeness(
            "**пауза и смена угла зрения**. Это помогает пересмотреть ситуацию."
        )
        == []
    )
    assert (
        validate_position_completeness(
            "**пауза и смена угла зрения**. Это помогает пересмотреть ситуацию. "
            "Второе наблюдение раскрывает дополнительный нюанс карты."
        )
        == []
    )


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
        assert item_schemas[0]["properties"]["position_answer"]["maxLength"] == 260
        assert "core_claim" not in item_schemas[0]["properties"]
        assert schema["properties"]["synthesis_positions"]["minItems"] == 2
        assert schema["properties"]["synthesis_positions"]["maxItems"] == 3
        assert "synthesis" in schema["properties"]
        assert "synthesis" in schema["required"]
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


def test_pipeline_keeps_false_numeric_claim_blocked_without_auto_repair(monkeypatch):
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
                    else (
                        f"Позиция {position['n']} раскрывает отдельную сторону вопроса. "
                        "Дополнительно карта указывает на важный нюанс."
                    )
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
    assert result["calls"] == 1
    assert len(calls) == 1
    assert len(result["raw_model_responses"]) == 1
    assert "Число 4 повторяется" in result["text"]
    assert any(flag["severity"] == "blocker" for flag in result["flag_details"])


def test_pipeline_uses_independent_auditor_with_one_targeted_repair(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    "Это указывает на отдельную сторону вопроса в текущем положении. "
                    "Дополнительно карта предлагает рассмотреть её без поспешных выводов."
                ),
                "position_fit": "fit",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "В раскладе соседствуют несколько самостоятельных тем.",
        "advice": "Проверьте факты перед следующим шагом.",
    }
    calls = []
    message_bodies = []

    def fake_chat(self, messages, *, schema=None):
        calls.append(schema)
        message_bodies.append(messages)
        if "positions" in schema["properties"]:
            return json.dumps(initial, ensure_ascii=False)
        if "issues" in schema["properties"]:
            audit_count = sum("issues" in item["properties"] for item in calls)
            if audit_count in {1, 2}:
                return json.dumps(
                    {
                        "issues": [
                            {
                                "field": "position_situation",
                                "kind": "causal_overreach",
                                "confidence": "medium",
                                "excerpt": "отдельную сторону вопроса в текущем положении",
                                "basis": build_reading_facts(draws)["positions"][0]["meaning"],
                                "reason": "добавлено неподтверждённое развитие смысла",
                                "suggested_rewrite": (
                                    ""
                                    if audit_count == 1
                                    else "**самостоятельный взгляд и ясность** "
                                    "Карта описывает самостоятельный взгляд на ситуацию без "
                                    "лишнего шума. Второе предложение уточняет, что решение "
                                    "лучше принимать после спокойного наблюдения."
                                ),
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            return json.dumps({"issues": []})
        assert schema["required"] == ["position_situation"]
        return json.dumps(
            {
                "position_situation": (
                    "**отдельная сторона вопроса** Это указывает на отдельную сторону вопроса "
                    "в текущем положении. Дополнительно карта предлагает рассмотреть её без "
                    "поспешных выводов."
                )
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Что происходит?",
            "draws": draws,
            "deck": "jane_austen",
            "runtime_settings": {
                "ollama_chat_model": "writer-model",
                "critic_enabled": True,
                "ollama_audit_model": "critic-model",
                "capture_audit_trace": True,
            },
        }
    )

    assert len(calls) == 2
    assert result["calls"] == 2
    assert "Это указывает на отдельную сторону вопроса" in result["text"]
    assert any(item["code"] == "independent_audit_review" for item in result["flag_details"])
    writer_payload_text = message_bodies[0][1]["content"].split(
        "Фон расклада — готовая справочная формулировка, если порог сработал.\n", 1
    )[1]
    writer_payload = json.loads(writer_payload_text)
    assert writer_payload["positions"][0]["verified_meaning"]
    assert writer_payload["positions"][0]["response_contract"]
    assert writer_payload["positions"][0]["verified_keywords"]
    assert result["writer_trace"][0]["messages"][0]["content"]
    critic_payload = json.loads(message_bodies[1][1]["content"])
    assert critic_payload["verified_positions"][0]["verified_meaning"]
    assert critic_payload["verified_positions"][0]["response_contract"]
    assert "story_evidence" in critic_payload
    critic_instructions = critic_payload["instructions"]
    assert "Вопрос задаёт тему, но НЕ подтверждает биографические факты" in critic_instructions
    assert "что создало напряжение в подготовке" in critic_instructions
    assert (
        "«вероятно» и «возможно» сами по себе не оправдывают выдуманные детали"
        in critic_instructions
    )
    assert "важно успевать за темпом" in critic_instructions
    assert "«события ускоряются» и «события ускорятся» тоже равнозначны" in critic_instructions
    assert "работа/процесс мог превращаться в рутину" in critic_instructions
    assert "считай их параллельными проявлениями" in critic_instructions
    assert "нетерпение и вспыльчивость, а начатое может" in critic_instructions
    assert "сопровождаемый новостями и быстрыми решениями" in critic_instructions
    assert "если продолжать цепляться за старое, кризис может затянуться" in critic_instructions
    assert "самолюбие мешает увидеть реальную картину успеха" in critic_instructions
    assert [item["stage"] for item in result["audit_trace"]] == ["initial"]
    assert result["audit_trace"][0]["system_prompt"]
    assert not result.get("repair_trace")


def test_pipeline_does_not_run_repair_when_critic_reports_blocker(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": f"Позиция {position['n']}: отдельная сторона вопроса.",
                "position_fit": "fit",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "В раскладе соседствуют несколько самостоятельных тем.",
        "advice": "Проверьте факты перед следующим шагом.",
    }

    def fake_chat(self, messages, *, schema=None):
        if "positions" in schema["properties"]:
            return json.dumps(initial, ensure_ascii=False)
        if "issues" in schema["properties"]:
            return json.dumps(
                {
                    "issues": [
                        {
                            "field": "position_situation",
                            "kind": "wrong_card_meaning",
                            "confidence": "high",
                            "excerpt": "отдельная сторона вопроса",
                            "basis": build_reading_facts(draws)["positions"][0]["meaning"],
                            "reason": "значение карты не раскрыто",
                            "suggested_rewrite": "",
                        }
                    ]
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {key: initial["positions"][0]["interpretation"] for key in schema["required"]},
            ensure_ascii=False,
        )

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Что происходит?",
            "draws": draws,
            "deck": "jane_austen",
            "runtime_settings": {
                "ollama_chat_model": "writer-model",
                "critic_enabled": True,
                "ollama_audit_model": "critic-model",
                "capture_audit_trace": True,
            },
        }
    )

    assert result["calls"] == 2  # writer + explicitly enabled critic; no repair call
    assert not any(item["code"] == "repair_no_change" for item in result["flag_details"])
    assert result.get("repair_trace", []) == []


def test_review_only_position_flags_do_not_trigger_repair(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    "**отдельные темы** Нетерпение и вспыльчивость могут привести к тому, "
                    "что обсуждение будет прервано. Это вероятная тенденция будущего."
                ),
                "position_fit": "fit",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "В раскладе соседствуют несколько самостоятельных тем.",
        "advice": "Проверьте факты перед следующим шагом.",
    }
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append(schema)
        return json.dumps(initial, ensure_ascii=False)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Как будет развиваться разговор?",
            "draws": draws,
            "deck": "jane_austen",
            "runtime_settings": {"ollama_chat_model": "writer-model"},
        }
    )

    assert len(calls) == 1
    assert result["calls"] == 1
    assert not result.get("repair_trace")


def test_saved_singlepass_run_position_causality_severity_regression():
    runs_path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "structured_quality_runs_2026-12-22_singlepass.jsonl"
    )
    records = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 25
    severities = {"info": 0, "review": 0, "blocker": 0}
    causal_count = 0

    for record in records:
        positions = resolve_spread_positions(record["spread_id"])
        facts = build_reading_facts(
            record["draws"],
            positions=positions,
            spread_id=record["spread_id"],
        )
        issues = validate_position_causal_claims(record["structured"]["positions"], facts)
        causal_count += len(issues)
        for issue in issues:
            severities[position_causality_severity(issue, facts)] += 1

    assert causal_count == 28
    # One formerly-review causal phrase is directly grounded in the selected card's
    # verified meaning, so the current severity policy correctly classifies it as info.
    assert severities == {"info": 17, "review": 11, "blocker": 0}


@pytest.mark.parametrize(
    ("title", "meaning", "excerpt", "expected"),
    [
        (
            "Прошлое",
            "нетерпение и вспыльчивость",
            "из-за нетерпения обсуждение прервано",
            "review",
        ),
        (
            "Настоящее",
            "нетерпение и вспыльчивость",
            "из-за нетерпения обсуждение прервано",
            "review",
        ),
        (
            "Будущее",
            "нетерпение и вспыльчивость",
            "из-за нетерпения обсуждение прервано",
            "info",
        ),
        (
            "Результат",
            "нетерпение и вспыльчивость",
            "из-за страха обсуждение прервано",
            "review",
        ),
        (
            "Что мешает",
            "нетерпение и вспыльчивость",
            "нетерпение мешает обсуждению",
            "info",
        ),
        (
            "Риск",
            "нетерпение и вспыльчивость",
            "из-за страха обсуждение прервано",
            "review",
        ),
        (
            "Совет",
            "нетерпение и вспыльчивость",
            "нетерпение мешает обсуждению",
            "info",
        ),
    ],
)
def test_position_causality_severity_respects_position_role(title, meaning, excerpt, expected):
    facts = {
        "positions": [
            {
                "position_id": "p1",
                "position_title": title,
                "position_focus": title,
                "response_contract": title,
                "meaning": meaning,
            }
        ]
    }
    issue = {"position_id": "p1", "excerpt": excerpt}
    assert position_causality_severity(issue, facts) == expected


@pytest.mark.parametrize(
    "title",
    ["Вы", "Партнёр", "Отношения", "Где я сейчас?", "Что вас связывает", "Вы / ваш подход"],
)
def test_person_or_relationship_state_positions_require_explicit_qualification(title):
    facts = {
        "positions": [
            {"position_id": "position_1", "position_title": title, "meaning": "эмпатия и доброта"}
        ]
    }
    answer = {
        "position_id": "position_1",
        "interpretation": "Вы проявляете эмпатию и доброту, создавая эмоциональную безопасность.",
    }

    issues = validate_person_state_qualification([answer], facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "position_1"
    assert "без явной оговорки" in issues[0]["reason"]


@pytest.mark.parametrize(
    "interpretation",
    [
        "Карта может указывать на стремление к близости; это не подтверждает чувства партнёра.",
        "Возможно, вас связывает общая тема ответственности, но это стоит проверить в разговоре.",
        "Возможно, здесь проявляется эмпатия одного из партнёров, но не обязательно обоих.",
        "Стоит проверить, не описывает ли карта символическую возможность, а не факт отношений.",
        (
            "Возможно, карта описывает ситуацию, где партнёр держит благополучие на чужих "
            "ресурсах. Стоит сверить это с тем, как он относится к вашим границам."
        ),
    ],
)
def test_person_or_relationship_state_positions_accept_qualified_language(interpretation):
    facts = {
        "question": "Что вас связывает в отношениях?",
        "positions": [
            {"position_id": "position_1", "position_title": "Партнёр", "meaning": "эмпатия"}
        ]
    }
    answer = {"position_id": "position_1", "interpretation": interpretation}

    assert validate_person_state_qualification([answer], facts) == []


def test_person_state_heading_omits_raw_keyword_label():
    relationship_fact = {
        "position_title": "Вы",
        "position_focus": "Вы. Ваши чувства и ожидания.",
    }
    work_fact = {
        "position_title": "Где вы сейчас",
        "position_focus": "Где вы сейчас. Текущее положение на работе.",
    }

    assert is_person_state_position(relationship_fact)
    assert _position_heading("жадность и косность", relationship_fact) == ""
    assert not is_person_state_position(work_fact)
    assert _position_heading("нетерпение и пустые усилия", work_fact) == (
        "нетерпение и пустые усилия"
    )


def test_past_position_heading_is_omitted_when_answer_already_names_symbolic_theme():
    past_fact = {
        "position_title": "Прошлое пары",
        "position_focus": "Символическая тема прошлого, без реконструкции событий.",
    }

    assert _position_heading("разлад и неверный выбор", past_fact) == ""


@pytest.mark.parametrize(
    ("answer", "claim", "expected"),
    [
        (
            "разлад и неверный выбор Символическая тема прошлого — колебания.",
            "разлад и неверный выбор",
            "Символическая тема прошлого — колебания.",
        ),
        (
            "ПУТАНИЦА и жёсткость: В обучении важна точность.",
            "путаница и жесткость",
            "В обучении важна точность.",
        ),
        (
            "апатия и скука остаются возможной темой.",
            "апатия и скука",
            "остаются возможной темой.",
        ),
        (
            "практическая устойчивость помогает действовать.",
            "практическая опора",
            "практическая устойчивость помогает действовать.",
        ),
    ],
)
def test_repeated_core_claim_is_removed_only_when_it_is_an_exact_prefix(
    answer, claim, expected
):
    assert _strip_repeated_core_claim(answer, claim) == expected


def test_person_state_heading_is_omitted_in_rendered_reading_but_core_claim_remains_for_synthesis(
    monkeypatch,
):
    draws = [
        {"position_n": 1, "card_id": "teacups_lady", "reversed": False},
        {"position_n": 2, "card_id": "candles_01", "reversed": False},
        {"position_n": 3, "card_id": "coins_01", "reversed": False},
    ]
    positions = [
        {"n": 1, "title": "Партнёр", "meaning": "Его или её чувства и ожидания."},
        {"n": 2, "title": "Ситуация", "meaning": "Общее положение дел."},
        {"n": 3, "title": "Совет", "meaning": "Практический следующий шаг."},
    ]
    response = {
        "positions": [
            {
                "position_id": f"position_{index}",
                "card_id": draw["card_id"],
                "orientation": "upright",
                "position_answer": (
                    "Карта может указывать на заботу и мягкость в общении, "
                    "но не подтверждает устойчивую черту партнёра."
                    if index == 1
                    else "Карта раскрывает отдельный аспект вопроса и предлагает его обдумать."
                ),
                "position_fit": "fit",
            }
            for index, draw in enumerate(draws, start=1)
        ],
        "synthesis_positions": ["position_1", "position_2"],
        "synthesis": (
            "Эмпатия может поддержать разговор, но для ясного вывода важно сопоставить её "
            "с тем, как человек ведёт себя на деле."
        ),
        "advice": "Сопоставьте слова и поступки, прежде чем делать вывод.",
    }
    monkeypatch.setattr(
        OllamaClient,
        "chat",
        lambda self, messages, *, schema=None: json.dumps(response, ensure_ascii=False),
    )

    result = interpret_structured_reading(
        {
            "question": "Как понять отношение партнёра?",
            "deck": "jane_austen",
            "draws": draws,
            "positions": positions,
        }
    )

    first = result["structured"]["positions"][0]
    second = result["structured"]["positions"][1]
    assert not first["interpretation"].startswith("**")
    assert second["interpretation"].startswith("**")
    assert "Карта может указывать на заботу" in result["text"]
    assert "**" not in result["text"].split("Общая картина", 1)[0]
    first_keyword = result["facts"]["positions"][0]["keywords"][0]
    assert first_keyword.casefold() in result["structured"]["synthesis"].casefold()


@pytest.mark.parametrize(
    ("title", "focus"),
    [
        ("Скрытая возможность", "Скрытая возможность. То, чего вы пока не замечаете."),
        ("Где вы сейчас", "Где вы сейчас. Текущее положение на работе."),
        ("Настоящее", "Настоящее. Текущее состояние рабочей ситуации."),
        ("Ситуация (центр)", "Ситуация (центр). То, что сейчас происходит."),
    ],
)
def test_person_state_validator_ignores_non_personal_roles_with_you_word(title, focus):
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": title,
                "position_focus": focus,
                "response_contract": (
                    "Дай прямой ответ на вопрос позиции, сохраняя предмет вопроса пользователя."
                ),
                "meaning": "ясность и перемены",
            }
        ]
    }
    answer = {
        "position_id": "position_1",
        "interpretation": "Карта описывает текущую ситуацию и возможное направление развития.",
    }

    assert validate_person_state_qualification([answer], facts) == []


@pytest.mark.parametrize(
    ("title", "focus"),
    [
        ("Настоящее", "Настоящее. Состояние отношений сейчас."),
        ("Перспектива", "Перспектива. Куда движутся отношения."),
        ("Надежды и страхи", "Надежды и страхи. Ваши ожидания и опасения в этой связи."),
    ],
)
def test_person_state_validator_detects_relationship_focus_in_generic_position_titles(title, focus):
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": title,
                "position_focus": focus,
                "response_contract": (
                    "Дай прямой ответ на вопрос позиции, сохраняя предмет вопроса пользователя."
                ),
                "meaning": "доверие и близость",
            }
        ]
    }
    answer = {
        "position_id": "position_1",
        "interpretation": "Партнёр проявляет доверие и близость.",
    }

    assert len(validate_person_state_qualification([answer], facts)) == 1


def test_person_state_validator_uses_interpersonal_question_context_for_generic_situation():
    facts = {
        "question": "Как подойти к сложному разговору без поспешных выводов?",
        "positions": [
            {
                "position_id": "situation",
                "position_title": "Ситуация",
                "position_focus": "Общее положение дел.",
                "response_contract": "Опиши ситуацию в контексте вопроса.",
                "meaning": "взаимность и равноправный диалог",
            }
        ],
    }
    answer = {
        "position_id": "situation",
        "interpretation": (
            "Ситуация строится на взаимном притяжении и готовности обеих сторон "
            "к равноправному диалогу."
        ),
    }

    issues = validate_person_state_qualification([answer], facts)
    assert len(issues) == 1
    assert issues[0]["position_id"] == "situation"


def test_person_state_validator_accepts_qualified_mutual_claim_in_interpersonal_context():
    facts = {
        "question": "Как подойти к сложному разговору?",
        "positions": [
            {
                "position_id": "situation",
                "position_title": "Ситуация",
                "position_focus": "Общее положение дел.",
                "meaning": "взаимность и равноправный диалог",
            }
        ],
    }
    answer = {
        "position_id": "situation",
        "interpretation": (
            "Карта может указывать на взаимную готовность к разговору, "
            "но это не подтверждает позицию другого человека."
        ),
    }

    assert validate_person_state_qualification([answer], facts) == []


def test_person_state_validator_requires_qualification_in_the_sentence_with_the_claim():
    facts = {
        "question": "Что происходит между нами?",
        "positions": [
            {
                "position_id": "partner",
                "position_title": "Партнёр",
                "position_focus": "Возможное состояние и подход партнёра.",
                "meaning": "эмпатия и честность",
            }
        ],
    }
    answer = {
        "position_id": "partner",
        "interpretation": (
            "Партнёр обладает эмпатией и стремлением к честности. "
            "Карта может указывать на такую возможность, но её стоит проверить по поступкам."
        ),
    }

    issues = validate_person_state_qualification([answer], facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "partner"


@pytest.mark.parametrize(
    "prose",
    [
        "Партнёр может стремиться к честному диалогу, но это стоит проверить по поступкам.",
        "Партнёр может хотеть большей ясности; это предположение стоит сверить с разговором.",
        "Партнёр может ценить самостоятельность, однако карта не подтверждает это как факт.",
        "Партнёр может избегать сложных разговоров; проверьте, соответствует ли это его действиям.",
        "Партнёр может сохранять дистанцию, но это предположение стоит проверить по общению.",
    ],
)
def test_person_state_validator_accepts_qualified_person_claim_with_varied_verbs(prose):
    facts = {
        "question": "Что происходит между нами?",
        "positions": [
            {
                "position_id": "partner",
                "position_title": "Партнёр",
                "position_focus": "Возможное состояние и подход партнёра.",
                "meaning": "честность и самостоятельность",
            }
        ],
    }
    answer = {"position_id": "partner", "interpretation": prose}

    assert validate_person_state_qualification([answer], facts) == []


@pytest.mark.parametrize(
    ("title", "focus", "prose"),
    [
        (
            "Партнёр",
            "Партнёр. Его чувства и ожидания.",
            "Партнёр склонен беречь достигнутое и контролировать ситуацию.",
        ),
        (
            "Что вас связывает",
            "Что вас связывает. Общее, на чём держится связь.",
            "Вас связывает уже достигнутый успех, который требует совместного решения.",
        ),
        (
            "Что вас разделяет",
            "Что вас разделяет. Препятствия и расхождения.",
            "Вас разделяют зависимость, страх и привязанность к выгоде.",
        ),
        (
            "Вы",
            "Вы. Ваша позиция и отношение к ситуации.",
            "Ваша позиция закреплена на рутине и педантизме.",
        ),
    ],
)
def test_person_state_validator_flags_unqualified_adjectival_and_bond_claims(title, focus, prose):
    facts = {
        "question": "Как выстроить более спокойный диалог с близким человеком?",
        "positions": [
            {
                "position_id": "position_1",
                "position_title": title,
                "position_focus": focus,
                "meaning": "стабильность и близость",
            }
        ],
    }
    answer = {"position_id": "position_1", "interpretation": prose}

    assert len(validate_person_state_qualification([answer], facts)) == 1


def test_person_state_validator_accepts_qualification_attached_to_the_person_claim():
    facts = {
        "question": "Что происходит между нами?",
        "positions": [
            {
                "position_id": "partner",
                "position_title": "Партнёр",
                "position_focus": "Возможное состояние и подход партнёра.",
                "meaning": "эмпатия и честность",
            }
        ],
    }
    answer = {
        "position_id": "partner",
        "interpretation": (
            "Партнёр может проявлять эмпатию и стремление к честности; "
            "это стоит сверить с его поступками."
        ),
    }

    assert validate_person_state_qualification([answer], facts) == []


def test_person_state_validator_does_not_let_later_hedge_qualify_earlier_direct_claim():
    facts = {
        "question": "Как выстроить более спокойный диалог с близким человеком?",
        "positions": [
            {
                "position_id": "partner",
                "position_title": "Партнёр",
                "position_focus": "Партнёр. Его/её чувства и ожидания.",
                "meaning": "стабильность и контроль",
            }
        ],
    }
    answer = {
        "position_id": "partner",
        "interpretation": (
            "Партнёр склонен стремиться сохранить достигнутое и может проявлять контроль, "
            "что иногда воспринимается как закрытость. Стоит обсудить, насколько его желание "
            "стабильности не мешает открытому обмену."
        ),
    }

    issues = validate_person_state_qualification([answer], facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "partner"


def test_generic_future_hedge_does_not_qualify_person_state_claim():
    facts = {
        "positions": [
            {"position_id": "position_1", "position_title": "Партнёр", "meaning": "эмпатия"}
        ]
    }
    answer = {
        "position_id": "position_1",
        "interpretation": (
            "Возможно, в ближайшее время появится новая возможность для встречи. "
            "Партнёр сохраняет дистанцию."
        ),
    }

    assert len(validate_person_state_qualification([answer], facts)) == 1


def test_person_state_validator_does_not_require_qualification_without_person_claim():
    facts = {
        "positions": [
            {
                "position_id": "present",
                "position_title": "Настоящее",
                "position_focus": "Настоящее. Состояние отношений сейчас.",
            }
        ]
    }
    answer = {
        "position_id": "present",
        "interpretation": (
            "Сейчас на первый план выходит необходимость баланса и постепенного движения "
            "к гармонии."
        ),
    }

    assert validate_person_state_qualification([answer], facts) == []


@pytest.mark.parametrize(
    "interpretation",
    [
        "В основе ситуации лежит разлад или выбор, сделанный под влиянием страха.",
        "Важно не воспринимать прошлые колебания как доказательство неверного решения.",
        "Идеи когда-то подтолкнули к началу общения или новому делу.",
        "В прошлом это могло проявляться как склонность к спешке.",
    ],
)
def test_past_position_validator_flags_reconstructed_life_events(interpretation):
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Прошлое пары",
                "position_focus": "Прошлое пары. Опыт, который влияет на сегодня.",
            }
        ]
    }
    issues = validate_past_biographical_claims(
        [{"position_id": "past", "interpretation": interpretation}], facts
    )

    assert len(issues) == 1
    assert issues[0]["position_id"] == "past"


@pytest.mark.parametrize(
    "interpretation",
    [
        "Символическая тема прошлого — выбор и необходимость сверяться с ценностями.",
        "Символическая тема прошлого — разлад, сомнения и страх перед выбором.",
        "Карта раскрывает тему внутренней неуверенности, не описывая конкретный эпизод.",
    ],
)
def test_past_position_validator_accepts_symbolic_themes_without_biography(interpretation):
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Прошлое",
                "position_focus": "Прошлое. Что привело к ситуации.",
            }
        ]
    }
    assert (
        validate_past_biographical_claims(
            [{"position_id": "past", "interpretation": interpretation}], facts
        )
        == []
    )


def test_past_position_validator_still_flags_a_biographical_claim_after_symbolic_theme():
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Прошлое",
                "position_focus": "Прошлое. Что привело к ситуации.",
            }
        ]
    }
    answer = {
        "position_id": "past",
        "interpretation": (
            "Символическая тема прошлого — разлад или выбор, сделанный под влиянием страха. "
        "Возможно, ранее возникло расхождение между словами и чувствами."
        ),
    }

    issues = validate_past_biographical_claims([answer], facts)

    assert len(issues) == 1
    assert (
        "сделанный под влиянием" in issues[0]["excerpt"]
        or "ранее возникло" in issues[0]["excerpt"]
    )


def test_past_position_validator_flags_causal_addendum_inside_symbolic_sentence():
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Прошлое",
                "position_focus": "Прошлое. Что привело к ситуации.",
            }
        ]
    }
    answer = {
        "position_id": "past",
        "interpretation": (
            "Символическая тема прошлого — разлад или выбор под влиянием страха и сомнений, "
            "что могло создать расхождение между словами и реальными чувствами."
        ),
    }

    issues = validate_past_biographical_claims([answer], facts)

    assert len(issues) == 1
    assert "могло создать" in issues[0]["excerpt"]


def test_past_position_validator_flags_unverified_decision_hidden_after_symbolic_theme():
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Прошлое",
                "position_focus": "Прошлое. Что привело к ситуации.",
            }
        ]
    }
    answer = {
        "position_id": "past",
        "interpretation": (
            "Символическая тема прошлого — разлад и сомнения. "
            "Это состояние внутреннего несогласия с тем, что было принято ранее."
        ),
    }

    issues = validate_past_biographical_claims([answer], facts)

    assert len(issues) == 1
    assert "было принято ранее" in issues[0]["excerpt"]


def test_past_position_validator_flags_unsupported_state_preceding_current_situation():
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Недавнее прошлое",
                "position_focus": "Символическая тема недавнего прошлого.",
            }
        ]
    }
    answer = {
        "position_id": "past",
        "interpretation": (
            "Символическая тема недавнего прошлого — сомнение в себе и усталость. "
            "Это состояние истощения, которое предшествовало текущей ситуации."
        ),
    }

    issues = validate_past_biographical_claims([answer], facts)

    assert len(issues) == 1
    assert "предшествовало текущей ситуации" in issues[0]["excerpt"]


def test_past_position_validator_flags_claim_that_symbolic_steps_started_a_relationship():
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Прошлое пары",
                "position_focus": "Опыт, который влияет на сегодня.",
            }
        ]
    }
    answer = {
        "position_id": "past",
        "interpretation": (
            "Символическая тема прошлого — энтузиазм и свежие идеи, "
            "которые могли дать начало этому общению."
        ),
    }

    issues = validate_past_biographical_claims([answer], facts)

    assert len(issues) == 1
    assert "могли дать начало" in issues[0]["excerpt"]


@pytest.mark.parametrize(
    "interpretation",
    [
        "Символическая тема прошлого — разлад, который мог сформировать текущую ситуацию.",
        (
            "Символическая тема прошлого — энтузиазм и идеи, которые могли возникнуть "
            "в начале отношений."
        ),
        (
            "Символическая тема прошлого — первые шаги, которые могли быть слишком "
            "быстрыми или дерзкими."
        ),
        (
            "Символическая тема прошлого — свежие идеи, которые когда-то подтолкнули "
            "к началу общения."
        ),
        (
            "Символическая тема прошлого — идеи, которые могли проявляться как смелые "
            "первые шаги в паре."
        ),
    ],
)
def test_past_position_validator_flags_events_hidden_inside_symbolic_theme(interpretation):
    facts = {
        "positions": [
            {
                "position_id": "past",
                "position_title": "Прошлое",
                "position_focus": "Прошлое. Что привело к ситуации.",
            }
        ]
    }

    assert validate_past_biographical_claims(
        [{"position_id": "past", "interpretation": interpretation}], facts
    )


def test_person_state_validator_accepts_thematic_relationship_text_without_forced_hedge():
    facts = {
        "question": "Как выстроить более спокойный диалог с близким человеком?",
        "positions": [
            {
                "position_id": "present",
                "position_title": "Настоящее",
                "position_focus": "Настоящее. Состояние отношений сейчас.",
            }
        ],
    }
    answer = {
        "position_id": "present",
        "interpretation": (
            "Сейчас на первый план выходит необходимость баланса, умеренности и постепенного "
            "движения к гармонии."
        ),
    }

    assert validate_person_state_qualification([answer], facts) == []


@pytest.mark.parametrize(
    ("title", "focus", "interpretation"),
    [
        (
            "Что вас связывает",
            "Что вас связывает. Общее, на чём держится связь.",
            "Возможная общая тема — выбор пути и планирование совместных шагов; "
            "обсудите, куда вы готовы направить силы дальше.",
        ),
        (
            "Что вас разделяет",
            "Что вас разделяет. Препятствия и расхождения.",
            "Возможный источник дистанции — страх перемен; стоит сверить эту гипотезу "
            "с тем, как вы обсуждаете новые решения.",
        ),
    ],
)
def test_person_state_validator_accepts_explicitly_qualified_connection_and_distance(
    title, focus, interpretation
):
    facts = {
        "question": "Как выстроить более спокойный диалог с близким человеком?",
        "positions": [
            {
                "position_id": "relationship",
                "position_title": title,
                "position_focus": focus,
            }
        ],
    }
    answer = {"position_id": "relationship", "interpretation": interpretation}

    assert validate_person_state_qualification([answer], facts) == []


def test_person_state_validator_accepts_qualification_tied_to_symbolic_reading():
    facts = {
        "positions": [
            {"position_id": "position_1", "position_title": "Партнёр", "meaning": "эмпатия"}
        ]
    }
    answer = {
        "position_id": "position_1",
        "interpretation": (
            "Возможно, карта описывает проявление эмпатии одного из партнёров, "
            "но не подтверждает устойчивую черту характера."
        ),
    }

    assert validate_person_state_qualification([answer], facts) == []


@pytest.mark.parametrize(
    ("title", "focus", "interpretation"),
    [
        (
            "Что помогает",
            "Что помогает. Конкретный ресурс или поддержка.",
            "Вам может мешать склонность к конфликтам, из-за которой общение становится труднее.",
        ),
        (
            "Что мешает",
            "Что мешает. Препятствие или источник напряжения.",
            "Вашим ресурсом является эмпатия, которая поддерживает команду.",
        ),
    ],
)
def test_position_contract_conflicts_detect_clear_help_obstacle_reversal(
    title, focus, interpretation
):
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": title,
                "position_focus": focus,
            }
        ]
    }
    answers = [{"position_id": "position_1", "interpretation": interpretation}]

    issues = validate_position_contract_conflicts(answers, facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "position_1"


@pytest.mark.parametrize(
    ("title", "focus", "prose"),
    [
        (
            "Что помогает",
            "Что помогает. Ресурсы, навыки, поддержка.",
            (
                "Податливость чужому влиянию и нерешительность могут снижать вашу способность "
                "отстаивать границы."
            ),
        ),
        (
            "Результат",
            (
                "Результат. Вероятный итог, если действовать по совету карт. "
                "Дай практический подход или действие из значения карты."
            ),
            (
                "Благополучие, зависящее от чужих ресурсов или существующее напоказ, "
                "ставит под угрозу независимость."
            ),
        ),
    ],
)
def test_position_contract_conflicts_flag_help_as_obstacle_and_result_without_action(
    title, focus, prose
):
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": title,
                "position_focus": focus,
            }
        ]
    }
    answer = {"position_id": "position_1", "interpretation": prose}

    assert len(validate_position_contract_conflicts([answer], facts)) == 1


@pytest.mark.parametrize(
    "prose",
    [
        (
            "Зависимость от чужих ресурсов может ослабить самостоятельность; "
            "стоит проверить, какие задачи команда способна выполнять без внешней помощи."
        ),
        (
            "Результат потребует пересмотра распределения обязанностей "
            "и делегирования отдельных задач."
        ),
        (
            "Практический шаг — оценить доступные ресурсы "
            "и составить самостоятельный план действий."
        ),
    ],
)
def test_position_contract_conflicts_accepts_concrete_result_actions(prose):
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": "Результат",
                "position_focus": (
                    "Результат. Вероятный итог, если действовать по совету карт. "
                    "Дай практический подход или действие из значения карты."
                ),
            }
        ]
    }

    assert validate_position_contract_conflicts(
        [{"position_id": "position_1", "interpretation": prose}], facts
    ) == []


def test_position_contract_conflicts_still_flags_result_without_action():
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": "Результат",
                "position_focus": "Дай практический подход или действие из значения карты.",
            }
        ]
    }
    answer = {
        "position_id": "position_1",
        "interpretation": "Зависимость от чужих ресурсов может ослабить самостоятельность.",
    }

    assert len(validate_position_contract_conflicts([answer], facts)) == 1


def test_position_contract_conflict_validator_does_not_flag_correct_role_answer():
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": "Что помогает",
                "position_focus": "Что помогает. Конкретный ресурс или поддержка.",
            }
        ]
    }
    answers = [
        {
            "position_id": "position_1",
            "interpretation": "Ресурсом становится взаимопомощь и справедливый обмен.",
        }
    ]

    assert validate_position_contract_conflicts(answers, facts) == []


def test_position_alignment_does_not_treat_connection_contract_as_obstacle():
    facts = {
        "positions": [
            {
                "position_id": "connection",
                "position_title": "Что вас связывает",
                "position_focus": (
                    "Общее, на чём держится связь. Если значение описывает только страх, "
                    "самоограничение, резкость, спор, недоверие или расхождение слов и дел, "
                    "не называй это тем, что вас объединяет."
                ),
            }
        ]
    }
    answer = {
        "position_id": "connection",
        "position_fit": "fit",
        "interpretation": "Карта указывает на тему планирования и выбора направления.",
    }

    issues = validate_position_alignment([answer], facts)

    assert not any("не названо конкретное препятствие" in issue for issue in issues)


def test_position_alignment_does_not_duplicate_explicit_connection_uncertainty_review():
    from app.services.structured_reading import _connection_uncertainty_fallback

    facts = {
        "positions": [
            {
                "position_id": "connection",
                "position_title": "Что вас связывает",
                "position_focus": "Общее, на чём держится связь.",
            }
        ]
    }
    answer = {
        "position_id": "connection",
        "position_fit": "unclear",
        "interpretation": _connection_uncertainty_fallback(
            "Ограничения во многом внутренние; путь есть, но страх мешает его увидеть."
        ),
    }

    assert validate_position_alignment([answer], facts) == []


def test_position_contract_conflict_validator_accepts_constructive_action_for_help_position():
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": "Что помогает",
                "position_focus": "Что помогает. Конкретный ресурс или поддержка.",
            }
        ]
    }
    answers = [
        {
            "position_id": "position_1",
            "interpretation": (
                "Податливость чужому влиянию затрудняет взаимодействие. "
                "Чтобы не терять себя, важно выработать внутреннюю опору и "
                "не принимать все предложения на веру без проверки."
            ),
        }
    ]

    assert validate_position_contract_conflicts(answers, facts) == []


def test_position_contract_conflict_validator_accepts_boundary_setting_as_help_action():
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": "Что помогает",
                "position_focus": "Что помогает. Конкретный ресурс или поддержка.",
            }
        ]
    }
    answer = {
        "position_id": "position_1",
        "interpretation": (
            "Вам мешает податливость чужому влиянию. Чтобы сохранить самостоятельность, "
            "стоит сознательно отстоять свои границы."
        ),
    }

    assert validate_position_contract_conflicts([answer], facts) == []
    assert validate_person_state_qualification([answer], facts) == []


def test_position_contract_conflict_validator_skips_combined_crossing_role():
    facts = {
        "positions": [
            {
                "position_id": "position_1",
                "position_title": "Пересечение",
                "position_focus": "Что вызывает или усложняет ситуацию; помощь или помеха.",
            }
        ]
    }
    answers = [
        {
            "position_id": "position_1",
            "interpretation": "Сдержанность может помогать в одном, но мешать открытому разговору.",
        }
    ]

    assert validate_position_contract_conflicts(answers, facts) == []


def test_position_contract_conflicts_detect_celtic_cross_basis_as_chronological_past():
    facts = {
        "positions": [
            {
                "position_id": "basis",
                "position_title": "Основа",
                "position_focus": "Фундаментальный фактор ситуации, а не хронологическое прошлое.",
            }
        ]
    }
    answers = [
        {
            "position_id": "basis",
            "interpretation": "В прошлом вы находились в периоде восстановления.",
        }
    ]

    issues = validate_position_contract_conflicts(answers, facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "basis"
    assert "фундаментальном факторе" in issues[0]["reason"]


def test_position_contract_conflicts_accept_fundamental_basis_without_timeline():
    facts = {
        "positions": [
            {
                "position_id": "basis",
                "position_title": "Основа",
                "position_focus": "Фундаментальный фактор ситуации.",
            }
        ]
    }
    answers = [
        {
            "position_id": "basis",
            "interpretation": "В основе ситуации — потребность в устойчивости и ясных правилах.",
        }
    ]

    assert validate_position_contract_conflicts(answers, facts) == []


def test_forecast_validator_flags_categorical_future_event():
    facts = {
        "positions": [
            {
                "position_id": "position_12",
                "position_title": "Месяц 12",
                "position_focus": "Декабрь в течение рабочего года.",
            }
        ]
    }
    answers = [
        {
            "position_id": "position_12",
            "interpretation": "В декабре желание исполнится, а жизнь принесёт удовлетворение.",
        }
    ]

    issues = validate_forecast_certainty(answers, facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "position_12"


def test_forecast_validator_flags_a_possible_future_event_followed_by_a_chance_claim():
    facts = {
        "positions": [
            {
                "position_id": "position_7",
                "position_title": "Перспектива",
                "position_focus": "Куда движутся отношения.",
            }
        ]
    }
    answer = {
        "position_id": "position_7",
        "interpretation": (
            "В перспективе возможен момент подведения итогов, "
            "открывающий шанс начать общение с чистого листа."
        ),
    }

    assert len(validate_forecast_certainty([answer], facts)) == 1


def test_forecast_validator_accepts_qualified_future_tendency():
    facts = {
        "positions": [
            {
                "position_id": "position_3",
                "position_title": "Будущее",
                "position_focus": "Вероятное развитие ситуации.",
            }
        ]
    }
    answers = [
        {
            "position_id": "position_3",
            "interpretation": "Творческий процесс может ускориться; возможно, появятся новые идеи.",
        }
    ]

    assert validate_forecast_certainty(answers, facts) == []


def test_forecast_validator_accepts_masculine_qualified_possibility():
    facts = {
        "positions": [
            {
                "position_id": "near_future",
                "position_title": "Ближайшее будущее",
                "position_focus": "Что может проявиться вскоре.",
            }
        ]
    }
    answer = {
        "position_id": "near_future",
        "interpretation": (
            "В ближайшем будущем возможен неравный обмен или зависимость от помощи, "
            "если выбор будет сделан под давлением обстоятельств."
        ),
    }

    assert validate_forecast_certainty([answer], facts) == []


@pytest.mark.parametrize(
    "prose",
    [
        "В сентябре обещает проявиться устойчивость и независимость.",
        "В ноябре вспыхнет вдохновение и появится желание начать новое дело.",
        "Октябрь принесёт заметные результаты и признание.",
    ],
)
def test_forecast_validator_catches_month_promises_and_event_verbs(prose):
    facts = {
        "positions": [
            {
                "position_id": "month",
                "position_title": "Месяц 9",
                "position_focus": "Сентябрь в течение года.",
            }
        ]
    }
    answers = [{"position_id": "month", "interpretation": prose}]

    assert len(validate_forecast_certainty(answers, facts)) == 1


@pytest.mark.parametrize(
    "prose",
    [
        "В феврале может появиться заботливый человек.",
        "В феврале может состояться важная встреча.",
        "В декабре может исполниться давнее желание.",
        "В сентябре ощутим заслуженный достаток.",
        "Может возникнуть необходимость пересмотреть учебный график.",
        "В ноябре вспыхнет интерес к новому подходу.",
        "В апреле возможны резкие перемены.",
        "В ноябре вспыхивает вдохновение и силы для нового начинания.",
        "В августе посеянное начинает расти.",
        "В апреле знания могут разрушить шаткую конструкцию старых представлений.",
        "В ноябре возможна вспышка вдохновения и сил для нового начинания.",
        "В июне могут возникать эмоциональные блоки.",
    ],
)
def test_month_forecast_validator_flags_specific_events_even_with_qualification(prose):
    facts = {
        "positions": [
            {
                "position_id": "month",
                "position_title": "Месяц 2",
                "position_focus": "Февраль в течение года.",
            }
        ]
    }
    answers = [{"position_id": "month", "interpretation": prose}]

    assert len(validate_forecast_certainty(answers, facts)) == 1


@pytest.mark.parametrize(
    "prose",
    [
        "В феврале может быть важна тема взаимности и поддержки.",
        "Февральская тема — поиск устойчивости и честного обмена.",
    ],
)
def test_month_forecast_validator_keeps_thematic_tendencies(prose):
    facts = {
        "positions": [
            {
                "position_id": "month",
                "position_title": "Месяц 2",
                "position_focus": "Февраль в течение года.",
            }
        ]
    }
    answers = [{"position_id": "month", "interpretation": prose}]

    assert validate_forecast_certainty(answers, facts) == []


@pytest.mark.parametrize(
    "prose",
    [
        "Пора оценить результаты и решить, куда двигаться дальше.",
        "Остаётся найти силы, чтобы воплотить замысел в учебную практику.",
        "В октябре наступает период роста и щедрости.",
        "В обучении возможен период роста и плодотворности, когда важны комфорт и забота о себе.",
    ],
)
def test_month_forecast_validator_allows_action_orientations_and_thematic_periods(prose):
    facts = {
        "positions": [
            {
                "position_id": "month",
                "position_title": "Месяц 8",
                "position_focus": "Август в течение года.",
            }
        ]
    }
    answers = [{"position_id": "month", "interpretation": prose}]

    assert validate_forecast_certainty(answers, facts) == []


@pytest.mark.parametrize(
    "prose",
    [
        "В сфере обучения на первый план выходит практика.",
        "В феврале важна тема командной работы и обмена знаниями.",
        "Март — время внимательнее отнестись к качеству усвоения материала.",
    ],
)
def test_month_forecast_validator_accepts_thematic_present_tense_and_named_months(prose):
    facts = {
        "positions": [
            {
                "position_id": "month",
                "position_title": "Март",
                "position_focus": "Март. Основная тема и подсказка на месяц.",
            }
        ]
    }

    assert validate_forecast_certainty(
        [{"position_id": "month", "interpretation": prose}], facts
    ) == []


@pytest.mark.parametrize(
    "prose",
    [
        "Третий месяц требует внутренней стойкости и терпения.",
        "Четвёртый месяц может стать временем резкого пересмотра планов.",
        "Девятый месяц раскроется через любознательность и наблюдательность.",
        "Десятый месяц станет периодом роста и заботы.",
        "Одиннадцатый месяц принесёт тему новых идей.",
        "В пятом месяце появится много вариантов для обучения.",
        "Шестой месяц может быть отмечен эмоциональной закрытостью.",
    ],
)
def test_month_forecast_validator_flags_month_as_agent(prose):
    facts = {
        "positions": [
            {
                "position_id": "month",
                "position_title": "Месяц 2",
                "position_focus": "Основная тема и подсказка на месяц.",
            }
        ]
    }
    answers = [{"position_id": "month", "interpretation": prose}]

    assert len(validate_forecast_certainty(answers, facts)) == 1


def test_month_forecast_validator_accepts_explicit_thematic_framing():
    facts = {
        "positions": [
            {
                "position_id": "month",
                "position_title": "Месяц 2",
                "position_focus": "Основная тема и подсказка на месяц.",
            }
        ]
    }
    answers = [
        {
            "position_id": "month",
            "interpretation": "Тема месяца — командная работа и признание мастерства в учёбе.",
        }
    ]

    assert validate_forecast_certainty(answers, facts) == []


def test_forecast_validator_flags_unqualified_emergence_of_a_need():
    facts = {
        "positions": [
            {
                "position_id": "near_future",
                "position_title": "Ближайшее будущее",
                "position_focus": "Что вскоре произойдёт.",
            }
        ]
    }
    answers = [
        {
            "position_id": "near_future",
            "interpretation": (
                "В ближайшем будущем возникнет потребность перераспределить обязанности."
            ),
        }
    ]

    assert len(validate_forecast_certainty(answers, facts)) == 1


def test_forecast_validator_does_not_flag_conditional_dependency():
    facts = {
        "positions": [
            {
                "position_id": "position_5",
                "position_title": "Результат",
                "position_focus": "Вероятный результат.",
            }
        ]
    }
    answers = [
        {
            "position_id": "position_5",
            "interpretation": "Результат будет зависеть от того, насколько удастся договориться.",
        }
    ]

    assert validate_forecast_certainty(answers, facts) == []


def test_auxiliary_future_validator_flags_unqualified_advice_promise():
    issues = validate_auxiliary_future_promises(
        {"advice": "Доверьтесь прояснению истины, которое наступит естественным образом."}
    )

    assert len(issues) == 1
    assert issues[0]["field"] == "advice"


def test_auxiliary_future_validator_accepts_qualified_advice_possibility():
    issues = validate_auxiliary_future_promises(
        {"advice": "Прояснение может прийти постепенно, если дать себе время."}
    )

    assert issues == []


def test_language_integrity_blocks_foreign_writing_system_and_reviews_known_russian_errors():
    issues = validate_prose_language_integrity(
        {
            "advice": "Лучше直面 конкретные препятствия.",
            "position_4": "Вам разделяют разные взгляды на ситуацию.",
            "synthesis": "Возможен нетерпение и пересмотр отношений отношений.",
            "position_5": "Не стоит полагать на внешнюю поддержку.",
            "position_6": "Начатое дело может броситься на полпути.",
            "position_7": "Вам может проявляться резкость в разговоре.",
        }
    )

    assert any(
        issue["code"] == "foreign_script_contamination"
        and issue["severity"] == "blocker"
        and issue["field"] == "advice"
        for issue in issues
    )
    assert any(
        issue["code"] == "russian_language_quality"
        and issue["severity"] == "review"
        and issue["field"] == "position_4"
        for issue in issues
    )
    assert sum(issue["code"] == "russian_language_quality" for issue in issues) == 6


def test_language_integrity_catches_recently_observed_russian_collocation_regressions():
    issues = validate_prose_language_integrity(
        {
            "position_1": "Стоит найти внутренний наставник и не полагаться на случай.",
            "position_2": "Возможен облегчение после долгого напряжения.",
            "position_3": "Из-за внутренней стеной трудно говорить прямо.",
            "position_4": "Этот самоконтрола помогает обозначить границы.",
            "position_5": "Приоритеты могут выпасть из рук в напряжённый период.",
            "position_6": "Это время душевной утешительности.",
            "position_7": "Вам разделяет стремление к семейному счастью.",
            "position_8": "Леди Подсвечников в прямой положении указывает на уверенность.",
            "position_9": "Излишний критиканство мешает услышать коллег.",
            "position_10": "Возможно внутреннее разлад или колебания между вариантами.",
            "position_11": "В партнёра может проявляться стремление к контролю.",
            "position_12": "В обучении важна работа с вести и документами.",
        }
    )

    assert {issue["field"] for issue in issues} == {
        "position_1",
        "position_2",
        "position_3",
        "position_4",
        "position_5",
        "position_6",
        "position_7",
        "position_8",
        "position_9",
        "position_10",
        "position_11",
        "position_12",
    }
    assert all(issue["code"] == "russian_language_quality" for issue in issues)


def test_language_integrity_catches_new_agreement_and_idiom_errors():
    issues = validate_prose_language_integrity(
        {
            "position_1": (
                "Вы чувствуете внутренний разлад и избегайте полной ответственности."
            ),
            "position_2": "Если ничего не менять, начатое дело бросится на полпути.",
        }
    )

    assert {issue["field"] for issue in issues} == {"position_1", "position_2"}


def test_language_integrity_catches_additional_blind_review_typos():
    issues = validate_prose_language_integrity(
        {
            "position_1": "Придрывливость мешает спокойно оценить ситуацию.",
            "position_2": "Чуткость к новым весям помогает замечать перемены.",
        }
    )

    assert {issue["field"] for issue in issues} == {"position_1", "position_2"}


def test_position_contract_validator_distinguishes_connecting_and_separating_roles():
    facts = {
        "positions": [
            {"position_id": "connects", "position_title": "Что вас связывает"},
            {"position_id": "separates", "position_title": "Что вас разделяет"},
            {"position_id": "obstacle", "position_title": "Что мешает"},
            {"position_id": "opportunity", "position_title": "Скрытая возможность"},
        ]
    }
    answers = [
        {
            "position_id": "connects",
            "interpretation": "Вас разделяют разные представления о близости.",
        },
        {
            "position_id": "separates",
            "interpretation": "Вас связывает стремление к семейному благополучию.",
        },
        {
            "position_id": "obstacle",
            "interpretation": "Явного препятствия нет: успех сам становится ресурсом.",
        },
        {
            "position_id": "opportunity",
            "interpretation": "Возможно, мешает нетерпение и раздражение от пустых усилий.",
        },
    ]

    issues = validate_position_contract_conflicts(answers, facts)

    assert {issue["position_id"] for issue in issues} == {
        "connects",
        "separates",
        "obstacle",
        "opportunity",
    }


def test_position_contract_validator_ignores_negated_obstacle_check_in_hidden_opportunity():
    facts = {
        "positions": [
            {
                "position_id": "opportunity",
                "position_title": "Скрытая возможность",
                "position_focus": "Назови конструктивную возможность или ресурс.",
            }
        ]
    }
    answer = {
        "position_id": "opportunity",
        "position_fit": "fit",
        "interpretation": (
            "Скрытая возможность — научиться доверять собственным чувствам. "
            "Стоит проверить, не мешает ли тревога о материальной стороне гибкости."
        ),
    }

    assert validate_position_contract_conflicts([answer], facts) == []


def test_position_contract_validator_still_blocks_connection_written_as_obstacle():
    facts = {
        "positions": [
            {
                "position_id": "connection",
                "position_title": "Что вас связывает",
                "position_focus": (
                    "Общее, на чём держится связь. Не подменяй связь проблемой только "
                    "одного человека; не называй страх или препятствие общей темой."
                ),
            }
        ]
    }
    answer = {
        "position_id": "connection",
        "position_fit": "unclear",
        "interpretation": (
            "Возможная общая тема — внутренний страх, который мешает увидеть путь к диалогу."
        ),
    }

    issues = validate_position_contract_conflicts([answer], facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "connection"


def test_position_contract_validator_accepts_explicit_unclear_connection_disclaimer():
    facts = {
        "positions": [
            {
                "position_id": "connection",
                "position_title": "Что вас связывает",
                "position_focus": (
                    "Общее, на чём держится связь. Не подменяй связь проблемой только "
                    "одного человека; не называй страх или препятствие общей темой."
                ),
            }
        ]
    }
    answer = {
        "position_id": "connection",
        "position_fit": "unclear",
        "interpretation": (
            "Карта скорее описывает внутренний страх, но не даёт достаточной опоры "
            "для вывода об общей точке соприкосновения."
        ),
    }

    assert validate_position_contract_conflicts([answer], facts) == []


def test_position_contract_validator_accepts_runtime_connection_fallback():
    from app.services.structured_reading import _connection_uncertainty_fallback

    facts = {
        "question": "Что вас связывает в отношениях?",
        "positions": [
            {
                "position_id": "connection",
                "position_title": "Что вас связывает",
                "position_focus": (
                    "Общее, на чём держится связь. Не подменяй связь проблемой только "
                    "одного человека; не называй страх или препятствие общей темой."
                ),
            }
        ]
    }
    answer = {
        "position_id": "connection",
        "position_fit": "unclear",
        "interpretation": _connection_uncertainty_fallback(
            "Ограничения во многом внутренние; путь есть, но страх мешает его увидеть."
        ),
    }

    assert validate_position_contract_conflicts([answer], facts) == []
    assert validate_person_state_qualification([answer], facts) == []


def test_position_contract_validator_catches_conflict_disguised_as_shared_theme():
    facts = {
        "positions": [
            {
                "position_id": "connection",
                "position_title": "Что вас связывает",
                "position_focus": "Общее, на чём держится связь.",
            }
        ]
    }
    answer = {
        "position_id": "connection",
        "position_fit": "unclear",
        "interpretation": (
            "Возможная общая тема — резкость в словах и расхождение между сказанным и делами. "
            "Карта скорее указывает на риск конфликтов, чем на прочную опору для связи."
        ),
    }

    issues = validate_position_contract_conflicts([answer], facts)

    assert len(issues) == 1
    assert issues[0]["position_id"] == "connection"


def test_position_alignment_accepts_grounded_shadow_and_constructive_help():
    facts = {
        "positions": [
            {
                "position_id": "help",
                "position_title": "Что помогает",
                "position_focus": "Назови ресурс или конструктивный шаг.",
            },
            {
                "position_id": "obstacle",
                "position_title": "Что мешает",
                "position_focus": "Назови препятствие или теневую сторону.",
            },
            {
                "position_id": "opportunity",
                "position_title": "Скрытая возможность",
                "position_focus": "Назови ресурс и не повторяй описание препятствия.",
            },
            {
                "position_id": "obstacle_rest",
                "position_title": "Что мешает",
                "position_focus": "Назови препятствие или риск.",
            },
        ]
    }
    answers = [
        {
            "position_id": "help",
            "position_fit": "fit",
            "interpretation": (
                "Важно не уходить в сожаление, а увидеть и принять то, что осталось."
            ),
        },
        {
            "position_id": "obstacle",
            "position_fit": "tension",
            "interpretation": (
                "Слишком большая уверенность в успехе может стать помехой, "
                "если она закрывает глаза на реальные сложности."
            ),
        },
        {
            "position_id": "opportunity",
            "position_fit": "fit",
            "interpretation": (
                "Скрытая возможность — справедливый обмен ресурсами, "
                "в котором помощь возвращается взаимностью."
            ),
        },
        {
            "position_id": "obstacle_rest",
            "position_fit": "tension",
            "interpretation": (
                "Взаимодействие может тормозиться из-за выгорания или ощущения, "
                "что пауза закончилась, но силы ещё не восстановились."
            ),
        },
    ]

    assert validate_position_alignment(answers, facts) == []


def test_position_answer_schema_allows_concise_non_padded_interpretation():
    facts = build_reading_facts(sample_draws())
    schema = _response_schema(facts)
    position_schema = schema["properties"]["positions"]["items"]["oneOf"][0]
    assert position_schema["properties"]["position_answer"]["minLength"] == 45

    answer = StructuredPosition(
        position_id="position_1",
        card_id="candles_01",
        orientation="upright",
        core_claim="ясность и вдохновение",
        position_answer="Карта предлагает выбрать одну идею и дать ей развиться.",
        position_fit="fit",
    )
    assert len(answer.position_answer) < 80


def test_general_situation_position_does_not_require_person_state_qualification():
    facts = {
        "positions": [
            {"position_id": "position_1", "position_title": "Ситуация", "meaning": "напряжение"}
        ]
    }
    answer = {
        "position_id": "position_1",
        "interpretation": "Ситуация напряжённая и требует внимания.",
    }

    assert validate_person_state_qualification([answer], facts) == []


def test_person_state_qualification_flag_remains_visible_to_admin():
    flags = [
        {
            "severity": "review",
            "code": "person_state_qualification",
            "message": "Проверить оговорку.",
        },
        {"severity": "review", "code": "position_causality", "message": "Скрытая диагностика."},
    ]

    assert _visible_interpretation_flags(flags) == [flags[0]]


def test_pipeline_keeps_false_major_arcana_claim_blocked_without_auto_repair(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": (
                    "В раскладе три Старших аркана, поэтому тема становится судьбоносной."
                    if position["n"] == 1
                    else (
                        f"Позиция {position['n']} раскрывает отдельную сторону вопроса. "
                        "Дополнительно карта указывает на важный нюанс."
                    )
                ),
                "position_fit": "fit",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis": "В раскладе соседствуют несколько самостоятельных тем.",
        "advice": "Сопоставьте факты перед следующим шагом.",
    }
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append(schema)
        if len(calls) == 1:
            return json.dumps(initial, ensure_ascii=False)
        assert schema["required"] == ["position_situation"]
        return json.dumps(
            {"position_situation": "В раскладе заметны несколько самостоятельных тем."},
            ensure_ascii=False,
        )

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {"question": "Что происходит?", "draws": draws, "deck": "jane_austen"}
    )

    assert result["calls"] == 1
    assert "три Старших аркана" in result["text"]
    assert any(item["severity"] == "blocker" for item in result["flag_details"])


def test_saved_custom_positions_override_catalog_spread_positions(monkeypatch):
    def unexpected_catalog_resolution(*_args, **_kwargs):
        raise AssertionError("saved admin positions must take precedence over catalog positions")

    def fake_chat(_self, messages, *, schema=None):
        marker = (
            "Данные для интерпретации (счёт и сюжетные сведения сюда не входят):\n"
            "Фон расклада — готовая справочная формулировка, если порог сработал.\n"
        )
        writer_facts = json.loads(messages[1]["content"].split(marker, 1)[1])
        return json.dumps(
            {
                "positions": [
                    {
                        "position_id": item["position_id"],
                        "card_id": item["card_id"],
                        "orientation": item["orientation"],
                        "interpretation": "Карта описывает отдельный аспект вопроса.",
                        "position_fit": "fit",
                    }
                    for item in writer_facts["positions"]
                ],
                "synthesis": "В раскладе соседствуют несколько самостоятельных тем.",
                "advice": "Сопоставьте факты перед следующим шагом.",
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(
        "app.services.structured_reading.resolve_spread_positions",
        unexpected_catalog_resolution,
    )
    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Как рассмотреть ситуацию?",
            "deck": "jane_austen",
            "spread_id": "one_card",
            "positions": [
                {"n": 1, "title": "Изменённая ведущим позиция", "meaning": "Особый фокус"}
            ],
            "draws": [{"position_n": 1, "card_id": "candles_01", "reversed": False}],
        }
    )

    assert result["facts"]["positions"][0]["position_title"] == "Изменённая ведущим позиция"


def test_manual_rewrite_by_tag_uses_one_model_call_and_tag_specific_instruction(monkeypatch):
    calls = []

    def fake_chat(self, messages, *, schema=None):
        calls.append((messages, schema))
        return json.dumps(
            {"rewrite": "Карта может указывать на такую возможность."}, ensure_ascii=False
        )

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    from app.services.structured_reading import rewrite_reading_field_by_tag

    result = rewrite_reading_field_by_tag(
        "Партнёр проявляет эмпатию и заботу.",
        "categorical_claim",
        {"position_title": "Партнёр", "verified_meaning": "эмпатия и забота"},
        {"ollama_chat_model": "writer-model"},
    )
    assert result == "Карта может указывать на такую возможность."
    assert len(calls) == 1
    assert "Не приписывай черту обоим партнёрам" in calls[0][0][1]["content"]


@pytest.mark.parametrize(
    "ollama_host",
    [
        "https://localhost:11434",
        "http://localhost.attacker.invalid:11434",
        "http://127.0.0.1.attacker.invalid:11434",
        "http://user@localhost:11434",
    ],
)
def test_manual_rewrite_rejects_non_local_or_spoofed_ollama_hosts(monkeypatch, ollama_host):
    from types import SimpleNamespace

    from app.services.structured_reading import rewrite_reading_field_by_tag

    monkeypatch.setattr(
        "app.services.structured_reading.get_settings",
        lambda: SimpleNamespace(ollama_host=ollama_host),
    )

    def unexpected_chat(*_args, **_kwargs):
        raise AssertionError("Ollama must not be called for a non-local host")

    monkeypatch.setattr(OllamaClient, "chat", unexpected_chat)
    with pytest.raises(ValueError, match="только через локальный Ollama"):
        rewrite_reading_field_by_tag("Исходный текст", "categorical_claim", {}, {})


def test_writer_prompt_contains_cautious_person_language_and_before_after_examples():
    prompt = (Path(__file__).resolve().parents[1] / "data" / "system_prompt_ru.md").read_text(
        encoding="utf-8"
    )
    assert "Не приписывай одно качество обоим партнёрам сразу" in prompt
    assert "не повторяй формулировку вопроса" in prompt
    assert "неизбежно" in prompt
    assert prompt.count("Было:") >= 5
    assert "не повторяй заголовок дословно или синонимами" in prompt
    assert "Будущее — возможная тенденция, а не обещание" in prompt
    assert "звучит странно при чтении вслух" in prompt
    assert "отвечает ли каждое поле своей позиции" in prompt
    assert "Синтез — сопоставление, а не сюжет" in prompt
    assert "Соседство и хронологический порядок карт не доказывают причинность" in prompt
    assert "не реконструируй поступки, решения, переживания или события пользователя" in prompt
    assert "в прошлом могли быть сомнения или разлад" not in prompt.casefold()
    assert "отдельный keyword-заголовок не показывается" in prompt
    assert "сама фраза должна ясно передать значение карты" in prompt
    assert "не должно быть случайных символов" in prompt
    assert "Надежды и страхи" in prompt
    assert "полное проверенное название с мастью и ориентацией" in prompt
    assert "поступками" in prompt
    assert "месяц не должен быть действующим лицом" in prompt.casefold()
    assert "В сентябре может появиться заботливый человек" in prompt
    assert "Партнёр обладает эмпатией" in prompt
    assert "не повторяй одинаковые связки между соседними месяцами" in prompt.casefold()
    assert "партнёр склонен" in prompt.casefold()
    assert "третий месяц требует" in prompt.casefold()
    assert "Тема месяца —" in prompt
    assert "одного-двух предложений" in prompt


def test_writer_prompt_avoids_concrete_advice_template_leakage_and_requires_question_context():
    prompt = (Path(__file__).resolve().parents[1] / "data" / "system_prompt_ru.md").read_text(
        encoding="utf-8"
    )
    runtime = _build_writer_system_prompt("base", _field_budgets(), False)

    assert "не выводи" in prompt.casefold()
    assert "не выводи из" in runtime.casefold()
    assert "не используй универсальные рекомендации" in prompt.casefold()
    assert "не копируй универсальные советы" in runtime.casefold()
    assert "не реконструируй" in prompt.casefold()
    assert "не реконструируй" in runtime.casefold()
    assert "в прошлом могли быть сомнения или разлад" not in prompt.casefold()
    assert "одно конкретное действие пользователя" in prompt.casefold()
    assert "понятным объектом действия" in runtime.casefold()
    assert "не используй будущее время" in prompt.casefold()
    assert "не используй будущее время" in runtime.casefold()
    for text in (prompt, runtime):
        assert "аспект" in text.casefold()
        assert "вопрос" in text.casefold()
    assert "сформулировать собственные критерии решения и спокойно обозначить границы" not in prompt
    assert "какие задачи команда может выполнять самостоятельно" not in runtime


def test_runtime_writer_prompt_has_consistent_role_and_synthesis_rules():
    prompt = _build_writer_system_prompt("base", _field_budgets(), False)

    assert (
        "если из значения нельзя вывести помеху без домысла, поставь position_fit=unclear"
        in prompt
    )
    assert "Не пиши просто «явного препятствия нет»" in prompt
    assert "не повторяй препятствие" in prompt
    assert "Не предсказывай встречи, приглашения, новости" in prompt
    assert "возможную общую тему" in prompt
    assert "не утверждая взаимность" in prompt
    assert "не утверждай чужие чувства, мотивы, намерения или взаимность как факт" in prompt
    assert "не объясняй одну тему другой" in prompt
    assert "Не строй цепочку «если X, то Y»" in prompt
    assert "не используй его для повторного объяснения" in prompt
    assert "Обычно достаточно одного-двух предложений" in prompt
    assert "не сжимай ответ до телеграфного тезиса" in prompt
    assert "партнёр склонен" in prompt
    assert "Тема месяца —" in prompt
    assert "практический подход или действие" in prompt
    assert "каждое предложение с утверждением о человеке" in prompt
    assert "в каждом таком ответе нужна явная оговорка прямо в тексте" not in prompt
    assert "либо прямо скажи, что явного препятствия не видно" not in prompt


def test_base_and_runtime_synthesis_prompts_do_not_conflict():
    base = (
        Path(__file__).resolve().parents[1] / "data" / "system_prompt_ru.md"
    ).read_text(encoding="utf-8")
    prompt = _build_writer_system_prompt(base, _field_budgets(), False)

    assert "Покажи, как темы соседствуют" not in base
    assert "Сопоставь темы" in base
    assert "Не используй шаблон «В раскладе соседствуют темы…»" in prompt


def test_pipeline_trims_biographical_addendum_but_keeps_symbolic_past_theme(monkeypatch):
    draws = sample_draws()[:2]
    response = {
        "positions": [
            {
                "position_id": "position_1",
                "card_id": draws[0]["card_id"],
                "orientation": "reversed" if draws[0]["reversed"] else "upright",
                "interpretation": (
                    "**разлад и неверный выбор** Символическая тема прошлого — "
                    "энтузиазм, свежие идеи и смелые первые шаги в начале отношений. "
                    "Возможно, это могло сформировать текущую ситуацию."
                ),
                "position_fit": "fit",
            },
            {
                "position_id": "position_2",
                "card_id": draws[1]["card_id"],
                "orientation": "reversed" if draws[1]["reversed"] else "upright",
                "position_answer": (
                    "В текущей ситуации планы могут буксовать; стоит сверить расчёты "
                    "и ожидания перед разговором."
                ),
                "position_fit": "fit",
            },
        ],
        "synthesis_positions": ["position_1", "position_2"],
        "synthesis": "В раскладе одновременно заметны темы разлада и задержек.",
        "advice": "Перед разговором сверяйте планы с доступными ресурсами.",
    }
    monkeypatch.setattr(
        OllamaClient,
        "chat",
        lambda self, messages, *, schema=None: json.dumps(response, ensure_ascii=False),
    )

    result = interpret_structured_reading(
        {
            "question": "Как подготовиться к разговору?",
            "deck": "jane_austen",
            "draws": draws,
            "positions": [
                {
                    "n": 1,
                    "title": "Прошлое",
                    "meaning": "Разлад, сомнения и выбор под влиянием страха.",
                },
                {
                    "n": 2,
                    "title": "Настоящее",
                    "meaning": "Задержки и необходимость пересмотреть расчёты.",
                },
            ],
        }
    )

    past_text = result["structured"]["positions"][0]["interpretation"]
    assert "Символическая тема прошлого" in past_text
    assert "могли возникнуть" not in past_text
    assert "могло сформировать" not in past_text
    assert "в начале отношений" not in past_text
    assert "первые шаги" not in past_text
    assert any(flag["code"] == "past_biographical_trimmed" for flag in result["flag_details"])
    assert not any(
        flag["severity"] == "blocker" and flag["code"] == "past_biographical_reconstruction"
        for flag in result["flag_details"]
    )


def test_pipeline_adds_card_grounded_action_when_help_position_only_describes_obstacle(
    monkeypatch,
):
    draws = [
        {"position_n": 1, "card_id": "teacups_04", "reversed": False},
        {"position_n": 2, "card_id": "teacups_lord", "reversed": True},
        {"position_n": 3, "card_id": "quills_04", "reversed": True},
        {"position_n": 4, "card_id": "coins_06", "reversed": False},
        {"position_n": 5, "card_id": "coins_09", "reversed": True},
    ]
    positions = [
        (
            "В текущей ситуации заметна эмоциональная усталость и апатия, "
            "из-за чего вы можете не замечать предложения коллег."
        ),
        (
            "Взаимодействие может затрудняться нежеланием брать на себя ответственность "
            "или податливостью чужому влиянию, что мешает проявить инициативу в"
        ),
        (
            "Препятствием становится выгорание, когда пауза не приносит восстановления сил."
        ),
        (
            "Скрытая возможность заключается во взаимопомощи и справедливом обмене ресурсами."
        ),
        (
            "Итогом может стать благополучие, которое важно не строить на чужих ресурсах."
        ),
    ]
    response = {
        "positions": [
            {
                "position_id": f"position_{index}",
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "interpretation": answer,
                "position_fit": "fit",
            }
            for index, (draw, answer) in enumerate(zip(draws, positions, strict=True), start=1)
        ],
        "synthesis_positions": ["position_2", "position_4"],
        "synthesis": "В раскладе одновременно заметны темы самостоятельности и взаимопомощи.",
        "advice": (
            "Обсудите распределение задач и заранее обозначьте, где нужна взаимная поддержка."
        ),
    }
    monkeypatch.setattr(
        OllamaClient,
        "chat",
        lambda self, messages, *, schema=None: json.dumps(response, ensure_ascii=False),
    )

    result = interpret_structured_reading(
        {
            "question": "Что поможет наладить взаимодействие в небольшой команде?",
            "deck": "jane_austen",
            "spread_id": "career_5",
            "draws": draws,
        }
    )

    help_text = result["structured"]["positions"][1]["interpretation"]
    assert "Полезно заранее обозначить свою позицию" in help_text
    assert "инициативу. Полезно" in help_text
    assert "в Полезно" not in help_text
    assert any(flag["code"] == "position_help_action_added" for flag in result["flag_details"])
    assert not any(
        flag["code"] == "position_alignment"
        and "Позиция «Что помогает»" in flag["detail"]
        for flag in result["flag_details"]
    )
    assert not any(
        flag["severity"] == "blocker" and flag["code"] == "position_contract_mismatch"
        for flag in result["flag_details"]
    )


def test_causality_diagnostics_are_kept_in_metrics_not_admin_flags(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "position_answer": (
                    "Нетерпение может прервать обсуждение, поэтому разговор может не завершиться. "
                    "Это лишь один возможный сценарий развития событий."
                ),
                "position_fit": "fit",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis_positions": ["situation", "influences"],
        "advice": "Сопоставьте факты и выберите один проверяемый шаг.",
    }

    def fake_chat(self, messages, *, schema=None):
        return json.dumps(initial, ensure_ascii=False)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Как будет развиваться разговор?",
            "draws": draws,
            "deck": "jane_austen",
        }
    )
    assert not any(
        item["code"] in {"position_causality", "synthesis_causality", "repair_no_change"}
        for item in result["flag_details"]
    )
    assert "position_causality" in result["metrics"]["diagnostic_trace"]


def test_pipeline_rewrites_cross_position_causal_story_to_neutral_verified_themes(monkeypatch):
    draws = sample_draws()
    response = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "position_answer": (
                    "Карта раскрывает значимую сторону вопроса и предлагает рассмотреть её "
                    "без поспешного вывода о конкретных событиях."
                ),
                "position_fit": "fit",
            }
            for position, draw in zip(WHAT_WILL_HAPPEN_POSITIONS, draws, strict=True)
        ],
        "synthesis_positions": ["situation", "development"],
        "synthesis": (
            "Преобладают мечи: прошлое с разладом привело к нынешней задержке, "
            "а стойкость позволит выйти из тупика."
        ),
        "advice": "Сопоставьте доступные факты и выберите один проверяемый шаг.",
    }
    monkeypatch.setattr(
        OllamaClient,
        "chat",
        lambda self, messages, *, schema=None: json.dumps(response, ensure_ascii=False),
    )

    result = interpret_structured_reading(
        {
            "question": "Как будет развиваться разговор?",
            "deck": "jane_austen",
            "draws": draws,
        }
    )

    assert any(
        flag["severity"] == "review"
        and flag["code"] == "synthesis_rewritten"
        and flag["where"] == "synthesis"
        for flag in result["flag_details"]
    )
    assert not any(
        flag["severity"] == "blocker" and flag["code"] == "synthesis_causal_overreach"
        for flag in result["flag_details"]
    )
    assert not any(
        flag["severity"] == "blocker"
        and flag["code"] == "card_distribution_claim"
        and flag["where"] == "synthesis"
        for flag in result["flag_details"]
    )
    assert "Тема вопроса — «разговор»" in result["structured"]["synthesis"]
    assert "привело к" not in result["structured"]["synthesis"]
    assert "synthesis_causality" in result["metrics"]["diagnostic_trace"]
