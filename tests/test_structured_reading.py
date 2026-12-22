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
from app.services.reading_validation import (
    validate_distribution_claims,
    validate_position_alignment,
    validate_position_causal_claims,
    validate_reading_claims,
    validate_synthesis_claims,
)
from app.services.structured_reading import (
    WHAT_WILL_HAPPEN_DAY_POSITIONS,
    WHAT_WILL_HAPPEN_POSITIONS,
    StructuredPosition,
    StructuredReading,
    _field_budgets,
    _is_supported_parallel_phrase,
    _position_reading_focus,
    _position_response_contract,
    _response_schema,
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
    majors = [
        {"arcana": "major", "number": None, "rank": None} for _ in range(count - 1)
    ]
    courts = [
        {"arcana": "minor", "number": None, "rank": "lord", "suit": "coins"}
        for _ in range(count - 1)
    ]
    coins = [
        {"arcana": "minor", "number": 2, "rank": None, "suit": "coins"}
        for _ in range(count)
    ]

    assert validate_distribution_claims(
        f"В раскладе {count_word} Старших арканов.", majors
    )
    assert validate_distribution_claims(
        f"В раскладе {count_word} придворных карт.", courts
    )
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
    single_yes_no = resolve_spread_positions("yes_no_1")[0]["reading_focus"]
    assert "не придумывай" in obstacle.lower()
    assert "yes_no" in yes_no
    assert "ресурс" in helps
    assert "конструктивный шаг" in helps
    assert "полю yes_no" in single_yes_no


def test_position_response_contract_defines_the_direct_answer_type():
    help_contract = _position_response_contract("Что помогает")
    assert "ресурс" in help_contract
    assert "конструктивный шаг" in help_contract
    assert "не представляй саму слабость как ресурс" in help_contract
    assert "источник дистанции" in _position_response_contract("Что вас разделяет")
    assert "состояние или тенденцию этого месяца" in _position_response_contract("Март")
    assert "практический шаг" in _position_response_contract("Совет")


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
            )
        ],
        synthesis_positions=["position_1", "position_2"],
        advice="Сопоставьте доступные факты.",
    )
    assert reading.synthesis == (
        "В раскладе соседствуют темы «практическая устойчивость» и «внутренняя собранность»."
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
        assert item["properties"]["position_answer"]["minLength"] == 80
        assert item["properties"]["position_answer"]["maxLength"] == 260
        assert "core_claim" not in item["properties"]
        assert "nuance" not in item["properties"]
        assert "interpretation" not in item["properties"]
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


def test_pipeline_repairs_causal_synthesis_without_rewriting_other_fields(monkeypatch):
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
                "position_answer": (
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
    assert validate_position_completeness(
        "**пауза и смена угла зрения**. Это помогает пересмотреть ситуацию."
    ) == []
    assert validate_position_completeness(
        "**пауза и смена угла зрения**. Это помогает пересмотреть ситуацию. "
        "Второе наблюдение раскрывает дополнительный нюанс карты."
    ) == []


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
        assert "synthesis" not in schema["properties"]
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
    assert result["calls"] == 2
    assert len(calls) == 2
    assert len(result["raw_model_responses"]) == 2
    assert "Число 4 повторяется" not in result["text"]
    assert not any("число 4" in flag.lower() for flag in result["flags"])


def test_pipeline_uses_independent_auditor_repairs_and_rechecks(monkeypatch):
    draws = sample_draws()
    initial = {
        "positions": [
            {
                "position_id": position["id"],
                "card_id": draw["card_id"],
                "orientation": "reversed" if draw["reversed"] else "upright",
                "position_answer": (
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
                "ollama_audit_model": "critic-model",
                "capture_audit_trace": True,
            },
        }
    )

    assert len(calls) == 5
    assert result["calls"] == 5
    assert "Карта описывает самостоятельный взгляд на ситуацию" in result["text"]
    assert not any("Независимый аудит" in flag for flag in result["flags"])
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
    assert [item["stage"] for item in result["audit_trace"]] == [
        "initial",
        "post_repair",
        "final_check",
    ]
    assert result["audit_trace"][0]["system_prompt"]
    assert len(result["repair_trace"]) == 2
    assert result["repair_trace"][0]["user_prompt"]
    assert "удали его полностью" in result["repair_trace"][0]["user_prompt"]
    assert result["repair_trace"][1]["stage"] == "critic_suggested_rewrite"


def test_pipeline_blocks_when_targeted_repair_fails(monkeypatch):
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
        raise RuntimeError("synthetic repair outage")

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result = interpret_structured_reading(
        {
            "question": "Что происходит?",
            "draws": draws,
            "deck": "jane_austen",
            "runtime_settings": {
                "ollama_chat_model": "writer-model",
                "ollama_audit_model": "critic-model",
            },
        }
    )

    failed_repairs = [
        item for item in result["flag_details"] if item["code"] == "repair_issue"
    ]
    assert failed_repairs
    assert all(item["severity"] == "blocker" for item in failed_repairs)


def test_pipeline_repairs_false_major_arcana_distribution_claim(monkeypatch):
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

    assert result["calls"] == 2
    assert "три Старших аркана" not in result["text"]
    assert not any("преобладании Старших арканов" in flag for flag in result["flags"])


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
