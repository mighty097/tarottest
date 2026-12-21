from pathlib import Path

import app.services.ollama as ollama_module
from app.services.catalog import catalog
from app.services.ollama import OllamaClient, interpret_with_ollama
from app.services.reading_facts_reference import load_data, validate_response
from app.services.reading_validation import validate_reading_claims
from app.services.story_evidence import (
    build_story_layer,
    render_story_report,
    validate_story_draft,
    validate_story_layer,
)


def _draw_payload():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    draws = [
        {"card_id": "candles_03", "position_title": "Прошлое", "position_n": 1},
        {"card_id": "candles_02", "position_title": "Настоящее", "position_n": 2},
        {"card_id": "coins_lord", "position_title": "Будущее", "position_n": 3},
    ]
    return draws, [by_id[item["card_id"]] for item in draws]


def test_story_layer_keeps_same_novel_and_cross_novel_links_separate():
    draws, cards = _draw_payload()
    layer = build_story_layer(draws, cards, "jane_austen")

    assert len(layer["cards"]) == 3
    group = layer["novel_groups"][0]
    assert group["novel"] == "Мэнсфилд-парк"
    assert group["card_ids"] == ["candles_03", "candles_02"]
    assert any(fact["id"] == "mp_william_susan_siblings" for fact in group["facts"])
    assert "разных романов" in layer["cross_novel_note"]
    assert validate_story_layer(layer, cards) == []


def test_story_layer_uses_primary_text_facts_not_only_card_attribution():
    draws, cards = _draw_payload()
    layer = build_story_layer(draws, cards, "jane_austen")
    entries = {item["card_id"]: item for item in layer["cards"]}

    knife_facts = entries["candles_02"]["facts"]
    assert any("серебряный нож" in fact["fact_ru"] for fact in knife_facts)
    assert all(
        fact["id"] != "mp_william_susan_siblings"
        for item in entries.values()
        for fact in item["facts"]
    )
    assert any(
        fact["id"] == "mp_william_susan_siblings"
        for fact in next(
            group for group in layer["novel_groups"] if group["novel"] == "Мэнсфилд-парк"
        )["facts"]
    )
    assert all(fact["source_type"] == "primary_text" for fact in knife_facts)
    assert any(
        "Delaford" in source["locator"]
        for fact in entries["coins_lord"]["facts"]
        for source in fact["sources"]
    )


def test_story_report_carries_canonical_scenes_and_clickable_sources():
    draws, cards = _draw_payload()
    report = render_story_report(build_story_layer(draws, cards, "jane_austen"))

    assert "Сьюзен Прайс смотрит на серебряный нож" in report
    assert "Уильям Прайс" in report
    assert "https://www.gutenberg.org/files/161/161-h/161-h.htm" in report
    assert "Источники атрибуции изображения" in report
    assert "https://www.tarotmuse.com" in report
    assert "Межроманная связь" in report
    assert "сама по себе не означает" in report


def test_group_fact_names_only_the_cards_it_actually_connects():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    draws = [
        {"card_id": card_id, "position_title": card_id, "position_n": index}
        for index, card_id in enumerate(["candles_03", "candles_02", "maj_01_magician"], start=1)
    ]
    selected = [by_id[item["card_id"]] for item in draws]
    layer = build_story_layer(draws, selected, "jane_austen")

    report = render_story_report(layer)

    assert "maj_01_magician" in layer["novel_groups"][0]["card_ids"]
    assert "Подтверждённая связь между Тройка Подсвечников, Двойка Подсвечников" in report
    assert "Подтверждённая связь между Тройка Подсвечников, Двойка Подсвечников, Маг" not in report


def test_story_layer_flags_wrong_novel_assignment():
    draws, cards = _draw_payload()
    layer = build_story_layer(draws, cards, "jane_austen")
    layer["cards"][0]["novel"] = "Эмма"

    flags = validate_story_layer(layer, cards)
    assert any("не совпадает с cards.jsonl" in flag for flag in flags)


def test_lexical_retrieval_can_retrieve_curated_story_facts():
    documents = [
        {"id": "unrelated", "title": "Other", "text": "Романтические чувства."},
        {
            "id": "story_mp_susan_knife_dispute",
            "title": "Сюжетный факт: Мэнсфилд-парк",
            "text": "Сьюзен Прайс и серебряный нож; спор с Бетси.",
        },
    ]

    result = OllamaClient._lexical_documents("Сьюзен Прайс серебряный нож", documents, 1)

    assert [item["id"] for item in result] == ["story_mp_susan_knife_dispute"]


def test_story_draft_guard_rejects_character_and_novel_claims():
    draws, cards = _draw_payload()
    layer = build_story_layer(draws, cards, "jane_austen")

    flags = validate_story_draft(
        "Сьюзен Прайс смотрит вперёд, а Полковник Брэндон встречается с Уильямом Прайсом.",
        layer,
    )

    assert any("Сьюзен Прайс" in flag for flag in flags)
    assert any("Полковник Брэндон" in flag for flag in flags)
    assert any("Уильямом Прайсом" in flag for flag in flags)


def test_story_language_validator_does_not_flag_generic_scenario_word():
    data = load_data(Path(__file__).resolve().parents[1] / "data")
    facts = {"positions": [{"key": "pos_1"}], "motifs": []}
    response = {
        "positions": {"pos_1": "Возможный сценарий развития проекта остаётся открытым."},
        "synthesis": "В раскладе соседствуют две темы.",
        "advice": "Проверьте факты.",
    }

    flags = validate_response(facts, response, data, data["spec"]["limits"])

    assert not any(flag["code"] == "plot_language" for flag in flags)


def test_story_language_validator_still_flags_explicit_plot_words():
    data = load_data(Path(__file__).resolve().parents[1] / "data")
    facts = {"positions": [{"key": "pos_1"}], "motifs": []}
    response = {
        "positions": {"pos_1": "Сюжет романа раскрывает сцену встречи героев."},
        "synthesis": "В раскладе соседствуют две темы.",
        "advice": "Проверьте факты.",
    }

    flags = validate_response(facts, response, data, data["spec"]["limits"])

    assert any(flag["code"] == "plot_language" for flag in flags)


def test_numeric_validator_rejects_false_same_number_claim():
    _, cards = _draw_payload()

    flags = validate_reading_claims(
        "Две числовые карты с одинаковым номером (Тройка и Двойка) усиливают один мотив.",
        cards,
    )

    assert any("номера различаются (3, 2)" in flag for flag in flags)


def test_numeric_validator_rejects_unsupported_sequence_symbolism():
    _, cards = _draw_payload()

    flags = validate_reading_claims(
        "Числовая последовательность 3–2–1 показывает сужение фокуса.", cards
    )

    assert any("не задаёт отдельного значения последовательности" in flag for flag in flags)


def test_numeric_validator_rejects_unjustified_number_prevalence():
    _, cards = _draw_payload()

    flags = validate_reading_claims("Преобладание числа 3 в прошлом задаёт основной мотив.", cards)

    assert any("встречается 1 раз(а)" in flag for flag in flags)


def test_numeric_validator_rejects_specific_twice_claims_for_two_and_three():
    _, base_cards = _draw_payload()
    cards = [
        dict(base_cards[index % len(base_cards)], arcana="minor", number=number)
        for index, number in enumerate([2, 2, 3, 3, 4, 8])
    ]

    flags = validate_reading_claims(
        "Число 2 встречается дважды, а число 3 появляется дважды — это повторяющиеся мотивы.",
        cards,
    )

    assert any("число 2 повторяется" in flag and "встречается 2 раз(а)" in flag for flag in flags)
    assert any("число 3 повторяется" in flag and "встречается 2 раз(а)" in flag for flag in flags)


def test_numeric_validator_rejects_two_number_words_when_called_a_motif():
    _, base_cards = _draw_payload()
    cards = [
        dict(base_cards[index % len(base_cards)], arcana="minor", number=number)
        for index, number in enumerate([3, 3, 2, 4, 8])
    ]

    flags = validate_reading_claims(
        "Числа: две Тройки (рост, первые результаты) — мотив развития присутствует дважды.",
        cards,
    )

    assert any("число 3 повторяется" in flag and "встречается 2 раз(а)" in flag for flag in flags)


def test_numeric_validator_rejects_plural_repeated_rank_claim():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        by_id["candles_03"],
        by_id["quills_03"],
        by_id["coins_04"],
    ]

    flags = validate_reading_claims("Повторяющиеся тройки усиливают тему роста.", selected)

    assert any("число 3 повторяется" in flag and "встречается 2 раз(а)" in flag for flag in flags)


def test_numeric_validator_rejects_duplication_claim_when_number_occurs_once():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        by_id["candles_03"],
        by_id["quills_03"],
        by_id["coins_04"],
    ]

    flags = validate_reading_claims(
        "Есть дублирование числа 3 и числа 4, что усиливает тему структуры.", selected
    )

    assert any("число 3 повторяется" in flag and "встречается 2 раз(а)" in flag for flag in flags)
    assert any("число 4 повторяется" in flag and "встречается 1 раз(а)" in flag for flag in flags)


def test_numeric_validator_accepts_two_number_words_without_motif_claim():
    _, base_cards = _draw_payload()
    cards = [
        dict(base_cards[index % len(base_cards)], arcana="minor", number=number)
        for index, number in enumerate([3, 3, 2, 4, 8])
    ]

    flags = validate_reading_claims("В раскладе выпали две Тройки.", cards)

    assert flags == []


def test_numeric_validator_accepts_three_occurrences_when_claimed_as_repeated():
    _, cards = _draw_payload()
    three_number_cards = [dict(card, number=3) for card in cards]

    flags = validate_reading_claims(
        "Число 3 встречается трижды и образует повторяющийся мотив.", three_number_cards
    )

    assert flags == []


def test_numeric_validator_accepts_real_three_of_a_kind():
    _, cards = _draw_payload()
    same_number_cards = [dict(card, number=2) for card in cards[:2]]
    same_number_cards.append(dict(cards[2], number=2))

    flags = validate_reading_claims(
        "Повторяющийся номер усиливает мотив выбора.", same_number_cards
    )

    assert flags == []


def test_numeric_validator_rejects_false_explicit_count_of_cards_with_a_number():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        dict(by_id[card_id], number=number)
        for card_id, number in [
            ("candles_03", 3),
            ("coins_04", 4),
            ("quills_03", 3),
            ("coins_lady", None),
            ("maj_18_moon", None),
            ("coins_08", 8),
            ("coins_lord", None),
        ]
    ]

    flags = validate_reading_claims(
        "В раскладе три карты с числом 3, что усиливает мотив роста.", selected
    )

    assert any(
        "заявлено 3 карт с числом 3" in flag and "фактически в раскладе 2" in flag for flag in flags
    )
    assert any("Нельзя усиливать мотив числа 3" in flag for flag in flags)


def test_numeric_validator_accepts_accurate_neutral_count_of_cards_with_a_number():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        dict(by_id[card_id], number=number)
        for card_id, number in [("candles_03", 3), ("quills_03", 3), ("coins_04", 4)]
    ]

    assert validate_reading_claims("В раскладе две карты с числом 3.", selected) == []


def test_numeric_validator_rejects_repeated_number_claim_without_three_cards():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        dict(by_id[card_id], number=number)
        for card_id, number in [("candles_03", 3), ("quills_03", 3), ("coins_04", 4)]
    ]

    flags = validate_reading_claims(
        "Число 3 повторяется (Прошлое и Будущее), усиливая тему роста.", selected
    )

    assert any("число 3 повторяется" in flag for flag in flags)


def test_numeric_validator_parses_quoted_number_word_in_card_count_claim():
    cards, _, _ = catalog()
    by_id = {card["id"]: card for card in cards}
    selected = [
        dict(by_id[card_id], number=number)
        for card_id, number in [("candles_03", 3), ("quills_03", 3), ("coins_04", 4)]
    ]

    flags = validate_reading_claims("В раскладе четыре карты с числом «три».", selected)

    assert any("заявлено 4 карт с числом 3" in flag for flag in flags)


def test_interpretation_appends_verified_story_layer_and_audits_plot(monkeypatch):
    draws, _ = _draw_payload()
    monkeypatch.setattr(
        OllamaClient,
        "semantic_documents",
        lambda self, query, limit, deck_id: [
            {"id": "maj_19_sun", "title": "Солнце", "text": "Невыпавшая карта"},
            {"id": "spread_week_7", "title": "Неделя", "text": "Дополнительный документ расклада"},
            {
                "id": "story_ss_unselected_fact",
                "title": "Несвязанный сюжетный факт",
                "text": "Факт о персонаже из невыбранной карты.",
            },
            {
                "id": "story_mp_susan_knife_dispute",
                "title": "Выбранный сюжетный факт",
                "text": "Факт о Сьюзен, чья карта выпала.",
            },
        ],
    )
    responses = iter(
        [
            "Прошлое: Тройка Подсвечников показывает уже начатое дело. "
            "Настоящее: Двойка Подсвечников предлагает определить приоритет. "
            "Будущее: Лорд Монет предлагает опереться на надёжную структуру.",
            '{"verdict":"pass","issues":[]}',
        ]
    )
    user_prompts = []

    def fake_chat(self, messages, *, schema=None):
        if len(messages) > 1:
            user_prompts.append(messages[1]["content"])
        return next(responses)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result, model, flags = interpret_with_ollama(
        {
            "question": "Как лучше выстроить проект без распыления сил?",
            "deck": "jane_austen",
            "spread": {"id": "three_ppf", "name_ru": "Прошлое — настоящее — будущее"},
            "draws": draws,
        }
    )

    assert model == "qwen3.5:9b"
    assert "Сюжетный слой колоды" in result
    assert "Сьюзен Прайс смотрит на серебряный нож" in result
    assert "Colonel Brandon" in result or "Полковник Брэндон" in result
    assert flags == []
    assert "Невыпавшая карта" not in user_prompts[0]
    assert "Неделя (7 карт)" in user_prompts[0]
    assert "Несвязанный сюжетный факт" not in user_prompts[0]
    assert "Выбранный сюжетный факт" in user_prompts[0]


def test_interpretation_repairs_false_numeric_claim(monkeypatch):
    draws, _ = _draw_payload()
    monkeypatch.setattr(OllamaClient, "semantic_documents", lambda self, query, limit, deck_id: [])
    model_responses = iter(
        [
            "Прошлое: Тройка Подсвечников показывает уже начатое дело. "
            "Настоящее: Двойка Подсвечников. Две числовые карты с одинаковым номером "
            "(Тройка Подсвечников и Двойка Подсвечников) "
            "усиливают мотив выбора. Будущее: Лорд Монет указывает на устойчивую опору.",
            '{"verdict":"pass","issues":[]}',
            "Прошлое: Тройка Подсвечников показывает развитие уже начатого дела. "
            "Настоящее: Двойка Подсвечников предлагает выбрать направление. "
            "Будущее: Лорд Монет предлагает укрепить ресурсы и ответственность.",
            '{"verdict":"pass","issues":[]}',
        ]
    )
    prompts = []

    def fake_chat(self, messages, *, schema=None):
        if len(messages) > 1:
            prompts.append(messages[1]["content"])
        return next(model_responses)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result, _, flags = interpret_with_ollama(
        {
            "question": "Как лучше выстроить проект без распыления сил?",
            "deck": "jane_austen",
            "spread": {"id": "three_ppf", "name_ru": "Прошлое — настоящее — будущее"},
            "draws": draws,
        }
    )

    assert "одинаковым номером" not in result
    assert "предлагает выбрать направление" in result
    assert "ВАЛИДАЦИЯ НАШЛА ПРОБЛЕМЫ" in prompts[2]
    assert flags == []


def test_interpretation_repairs_missing_drawn_card_and_clears_stale_flags(monkeypatch):
    draws, _ = _draw_payload()
    monkeypatch.setattr(OllamaClient, "semantic_documents", lambda self, query, limit, deck_id: [])
    monkeypatch.setattr(ollama_module, "_audit_story_claims", lambda *args: [])
    responses = iter(
        [
            "Прошлое: Тройка Подсвечников показывает развитие. "
            "Настоящее: Двойка Подсвечников предлагает выбрать направление.",
            "Прошлое: Тройка Подсвечников показывает развитие. "
            "Настоящее: Двойка Подсвечников предлагает выбрать направление. "
            "Будущее: Лорд Монет предлагает укрепить ресурсы и опереться на надёжную структуру.",
        ]
    )
    prompts = []

    def fake_chat(self, messages, *, schema=None):
        prompts.append(messages[1]["content"])
        return next(responses)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result, _, flags = interpret_with_ollama(
        {
            "question": "Как лучше выстроить проект без распыления сил?",
            "deck": "jane_austen",
            "spread": {"id": "three_ppf", "name_ru": "Прошлое — настоящее — будущее"},
            "draws": draws,
        }
    )

    assert len(prompts) == 2
    assert "Не упомянуты карты: Лорд Монет" in prompts[1]
    assert "Будущее: Лорд Монет" in result
    assert not any("Не упомянуты карты" in flag for flag in flags)


def test_failed_repair_keeps_flags_for_the_original_text(monkeypatch):
    draws, _ = _draw_payload()
    monkeypatch.setattr(OllamaClient, "semantic_documents", lambda self, query, limit, deck_id: [])
    monkeypatch.setattr(ollama_module, "_audit_story_claims", lambda *args: [])
    responses = iter(
        [
            "Прошлое: Тройка Подсвечников. Настоящее: Двойка Подсвечников. "
            "Две Тройки усиливают повторяющийся мотив. Будущее: Лорд Монет.",
            "Прошлое: Тройка Подсвечников. Настоящее: Двойка Подсвечников.",
        ]
    )

    def fake_chat(self, messages, *, schema=None):
        return next(responses)

    monkeypatch.setattr(OllamaClient, "chat", fake_chat)
    result, _, flags = interpret_with_ollama(
        {
            "question": "Как лучше выстроить проект без распыления сил?",
            "deck": "jane_austen",
            "spread": {"id": "three_ppf", "name_ru": "Прошлое — настоящее — будущее"},
            "draws": draws,
        }
    )

    assert "Будущее: Лорд Монет" in result
    assert any("число 3 повторяется" in flag for flag in flags)
    assert not any("Не упомянуты карты: Лорд Монет" in flag for flag in flags)
    assert any("оставлен первоначальный вариант" in flag for flag in flags)
