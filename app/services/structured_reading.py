"""One-call structured reading pipeline for controlled experiments.

The model interprets supplied facts; Python owns card identity, positions,
orientation, arithmetic, canonical story references and final rendering.
"""

import json
import re
import time
from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import get_settings
from app.services.catalog import catalog
from app.services.reading_validation import (
    validate_position_alignment,
    validate_reading_claims,
    validate_synthesis_claims,
)
from app.services.story_evidence import (
    build_story_layer,
    render_story_report,
    validate_story_draft,
    validate_story_layer,
)

WHAT_WILL_HAPPEN_POSITIONS = [
    {"n": 1, "id": "situation", "title": "Что формирует ситуацию сейчас"},
    {"n": 2, "id": "influences", "title": "Что будет влиять на развитие"},
    {"n": 3, "id": "development", "title": "Как ситуация будет развиваться"},
    {"n": 4, "id": "hidden_factor", "title": "Что может оказаться неожиданным"},
    {"n": 5, "id": "outcome", "title": "К чему всё вероятнее всего приведёт"},
]


def _position_reading_focus(title: str, meaning: str) -> str:
    """Add a compact role-specific rubric without changing catalog wording."""
    base = f"{title}. {meaning.strip()}".strip()
    normalized = f"{title} {meaning}".casefold()
    additions: list[str] = []

    if any(
        term in normalized
        for term in (
            "препятств",
            "что мешает",
            "риск",
            "издержк",
            "цена перекоса",
            "усложняет",
            "что вас разделяет",
        )
    ):
        additions.append(
            "Назови конкретное ограничение, риск или напряжение, которое действительно есть "
            "в значении карты. Если карта поддерживающая и явного препятствия нет, не придумывай "
            "его: отметь отсутствие серьёзной помехи или неопределённость."
        )
    if any(
        term in normalized
        for term in (
            "совет",
            "следующий шаг",
            "что делать",
            "как поступить",
            "подходом пользоваться",
        )
    ):
        additions.append(
            "Дай практический подход или действие из значения карты; не подменяй совет прогнозом."
        )
    if any(
        term in normalized
        for term in ("итог", "результат", "перспектив", "будущее", "куда это ведёт", "к чему")
    ):
        additions.append(
            "Опиши вероятное развитие, а не гарантированный исход; не добавляй причины, "
            "которых нет в карте."
        )
    if any(
        term in normalized
        for term in ("прошлое", "что привело", "корни", "основани", "недавнее прошлое")
    ):
        additions.append(
            "Читай карту как предшествующий опыт или контекст; не выдавай его за "
            "доказанную единственную причину настоящего."
        )
    if "аргумент «за»" in normalized or "аргумент за" in normalized:
        additions.append(
            "Покажи только фактор в пользу «да», не формулируй общий итог за весь расклад."
        )
    if "аргумент «против»" in normalized or "аргумент против" in normalized:
        additions.append(
            "Покажи только фактор против или затруднение, не формулируй общий итог за весь расклад."
        )
    if "итоговый перевес" in normalized:
        additions.append(
            "Дай ясный итог «да», «нет» или «зависит от условий». Учитывай поле yes_no этой карты "
            "как один сигнал; если оно пустое или нейтральное, назови условие или неопределённость."
        )
    if "тон ответа определяется картой" in normalized:
        additions.append(
            "Дай ответ «да», «нет» или «зависит от условий» по полю yes_no карты; "
            "если значение нейтральное или отсутствует, не выдумывай определённость."
        )
    if "что помогает" in normalized or "ресурс" in normalized or "сильная сторона" in normalized:
        additions.append(
            "Назови конкретный ресурс или поддержку, которые уже присутствуют в значении карты; "
            "не превращай возможность в гарантированный результат."
        )
    if "скрытая возможность" in normalized:
        additions.append(
            "Покажи ресурс или направление, которое можно не замечать; "
            "не выдавай его за уже случившееся событие."
        )
    if "вариант а" in normalized or "вариант б" in normalized:
        additions.append(
            "Оцени только указанный вариант; не смешивай его последствия с другим вариантом."
        )
    if "надежды и страхи" in normalized:
        additions.append("Разделяй ожидания и опасения; не превращай страх в предсказание.")
    if "скрытое" in normalized or "скрытые влияния" in normalized or "слепое пятно" in normalized:
        additions.append(
            "Представляй скрытый фактор как возможную интерпретацию, а не установленный факт."
        )

    return " ".join([base, *additions])


def resolve_spread_positions(spread_id: str | None, deck_id: str = "jane_austen") -> list[dict]:
    """Resolve a supported catalog spread into stable structured position IDs."""
    if spread_id == "what_will_happen_day_6":
        return WHAT_WILL_HAPPEN_DAY_POSITIONS
    if spread_id in (None, "what_will_happen_5"):
        return WHAT_WILL_HAPPEN_POSITIONS

    _, spreads, _ = catalog(deck_id)
    spread = next((item for item in spreads if item["id"] == spread_id), None)
    if spread is None:
        raise ValueError(f"Неизвестная схема расклада: {spread_id}")
    source_positions = spread.get("positions", [])
    if not 1 <= len(source_positions) <= 10:
        raise ValueError("Лаборатория поддерживает схемы от 1 до 10 карт")
    if [item.get("n") for item in source_positions] != list(range(1, len(source_positions) + 1)):
        raise ValueError("Позиции схемы должны идти подряд от единицы")
    return [
        {
            "n": item["n"],
            "id": f"position_{item['n']}",
            "title": item["title"],
            "reading_focus": _position_reading_focus(item["title"], item.get("meaning", "")),
        }
        for item in source_positions
    ]


WHAT_WILL_HAPPEN_DAY_POSITIONS = [
    {
        "n": 1,
        "id": "main_event",
        "title": "Самое главное событие периода",
        "reading_focus": (
            "Главная тема или переживание периода. Внутреннее состояние — полноценный "
            "ответ на эту позицию: не ставь tension только потому, что карта описывает "
            "переживание, а не внешнее событие. Не превращай символ в гарантированную новость."
        ),
    },
    {
        "n": 2,
        "id": "what_pleases",
        "title": "Что порадует?",
        "reading_focus": (
            "Покажи, какая сторона значения карты может принести пользу, "
            "облегчение или удовлетворение."
        ),
    },
    {
        "n": 3,
        "id": "what_saddens",
        "title": "Что огорчит?",
        "reading_focus": (
            "Ищи причину огорчения только в переданном значении карты. Если прямая "
            "карта поддерживающая и её значение не содержит явного негативного элемента, "
            "не придумывай скрытую цену удовольствия, разочарование или потерю; укажи, "
            "что карта не даёт убедительного ответа для этой позиции, и поставь unclear. "
            "Не подменяй прямое значение перевёрнутым."
        ),
    },
    {
        "n": 4,
        "id": "what_surprises",
        "title": "Что удивит?",
        "reading_focus": (
            "Неожиданная сторона значения карты; придворная карта может быть "
            "человеком, качеством или способом взаимодействия."
        ),
    },
    {
        "n": 5,
        "id": "what_begins",
        "title": "Что начнётся?",
        "reading_focus": (
            "Назови процесс, решение или этап, который получает начало; "
            "учитывай точное значение карты."
        ),
    },
    {
        "n": 6,
        "id": "what_ends",
        "title": "Что закончится?",
        "reading_focus": (
            "Опиши процесс, состояние, ожидание или возможность, которые завершаются/отпускаются. "
            "Не превращай эту позицию в предупреждение о том, что может случиться позже, "
            "и не подменяй ответ общим советом быть осторожнее. Не утверждай причину "
            "упущения (спешка, жадность, ошибка, чужие действия), если она прямо не названа "
            "в значении карты; осторожность с вложениями — не доказательство причины. "
            "Выбери один объект завершения из значения карты; ending_target должен быть "
            "короткой формулировкой этого объекта, а interpretation должна прямо сказать, "
            "что именно он заканчивается/утрачивается. Используй формулировку, которую "
            "можно подтвердить словами meaning или keywords этой карты; не придумывай "
            "новую цель из общего контекста. Напиши одно короткое утверждение в форме "
            "«заканчивается [объект]». Не перечисляй альтернативы, не повторяй советную "
            "часть значения карты и не добавляй собственный совет."
        ),
    },
]


class StructuredPosition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    position_id: str
    card_id: str
    orientation: Literal["upright", "reversed"]
    interpretation: str = Field(min_length=1, max_length=500)
    position_fit: Literal["fit", "tension", "unclear"]
    position_reason: str = Field(min_length=8, max_length=240)
    ending_target: str = Field(default="", max_length=120)


class StructuredReading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    positions: list[StructuredPosition] = Field(min_length=1, max_length=10)
    synthesis: str = Field(min_length=1, max_length=700)
    advice: str = Field(min_length=1, max_length=400)
    uncertainties: list[Annotated[str, Field(max_length=180)]] = Field(
        default_factory=list, max_length=2
    )

    @model_validator(mode="after")
    def ending_target_matches_position(self):
        for position in self.positions:
            if position.position_id == "what_ends" and not position.ending_target.strip():
                raise ValueError("Для позиции what_ends требуется ending_target")
            if position.position_id != "what_ends" and position.ending_target.strip():
                raise ValueError("ending_target разрешён только для позиции what_ends")
        return self


def build_reading_facts(
    draws: list[dict], deck_id: str = "jane_austen", positions: list[dict] | None = None
) -> dict:
    """Build deterministic card/orientation/count facts for a fixed spread."""
    positions = positions or WHAT_WILL_HAPPEN_POSITIONS
    expected_count = len(positions)
    if len(draws) != expected_count:
        raise ValueError(f"Для этого расклада нужны ровно {expected_count} карт")
    if [item.get("position_n") for item in draws] != list(range(1, expected_count + 1)):
        raise ValueError(f"Позиции должны идти подряд от 1 до {expected_count}")
    ids: list[str] = []
    for item in draws:
        card_id = item.get("card_id")
        if not isinstance(card_id, str) or not card_id:
            raise ValueError("У каждой позиции должен быть задан card_id")
        ids.append(card_id)
    if len(set(ids)) != expected_count:
        raise ValueError("В тестовом раскладе карты не должны повторяться")

    cards, _, _ = catalog(deck_id)
    by_id = {card["id"]: card for card in cards}
    unknown = [card_id for card_id in ids if card_id not in by_id]
    if unknown:
        raise ValueError("Неизвестные карты: " + ", ".join(unknown))

    selected = []
    for item, position in zip(draws, positions, strict=True):
        card = by_id[item["card_id"]]
        reversed_card = bool(item.get("reversed", False))
        selected.append(
            {
                "position_n": position["n"],
                "position_id": position["id"],
                "position_title": position["title"],
                "position_focus": (
                    position.get("reading_focus") or position.get("meaning") or position["title"]
                ),
                "card_id": card["id"],
                "card_name": card["name_ru"],
                "orientation": "reversed" if reversed_card else "upright",
                "meaning": card.get("meaning_reversed" if reversed_card else "meaning_upright")
                or "Специальное значение не заполнено в датасете.",
                "keywords": card.get(
                    "keywords_reversed" if reversed_card else "keywords_upright", []
                )[:4],
                "arcana": card.get("arcana"),
                "suit": card.get("suit"),
                "rank": card.get("rank"),
                "number": card.get("number"),
                "tone": card.get("tone"),
                "yes_no": card.get("yes_no"),
            }
        )

    number_counts = Counter(
        item["number"]
        for item in selected
        if item["arcana"] == "minor" and item["number"] is not None
    )
    suit_counts = Counter(item["suit"] for item in selected if item["suit"])
    return {
        "deck": deck_id,
        "positions": selected,
        "counts": {
            "major_arcana": sum(item["arcana"] == "major" for item in selected),
            "reversed": sum(item["orientation"] == "reversed" for item in selected),
            "suits": dict(suit_counts),
            "pip_numbers": dict(number_counts),
            "strong_repeated_number_motifs": {
                str(number): count for number, count in number_counts.items() if count >= 3
            },
        },
    }


def _field_budgets(position_count: int, max_chars: int) -> dict[str, int]:
    """Separate concise prompt targets from larger schema ceilings."""
    count = max(1, position_count)
    interpretation_target = max(110, min(210, (max_chars - 1200) // count))
    synthesis_target = min(220, max(160, max_chars // 12))
    advice_target = min(150, max(100, max_chars // 20))
    uncertainty_target = min(85, max(60, max_chars // 30))
    return {
        "interpretation_target": interpretation_target,
        "interpretation_schema": min(320, interpretation_target + 50),
        "synthesis_target": synthesis_target,
        "synthesis_schema": min(420, synthesis_target + 140),
        "advice_target": advice_target,
        "advice_schema": min(260, advice_target + 70),
        "uncertainty_target": uncertainty_target,
        "uncertainty_schema": min(150, uncertainty_target + 40),
    }


def _response_schema(facts: dict, budgets: dict[str, int] | None = None) -> dict:
    positions = facts["positions"]
    budgets = budgets or _field_budgets(len(positions), 2500)
    position_schemas = []
    for position in positions:
        position_schemas.append(
            {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "position_id",
                    "card_id",
                    "orientation",
                    "interpretation",
                    "position_fit",
                    "position_reason",
                    "ending_target",
                ],
                "properties": {
                    "position_id": {"type": "string", "enum": [position["position_id"]]},
                    "card_id": {"type": "string", "enum": [position["card_id"]]},
                    "orientation": {"type": "string", "enum": [position["orientation"]]},
                    "interpretation": {
                        "type": "string",
                        "maxLength": budgets["interpretation_schema"],
                    },
                    "position_fit": {"type": "string", "enum": ["fit", "tension", "unclear"]},
                    "position_reason": {"type": "string", "minLength": 8, "maxLength": 240},
                    "ending_target": (
                        {"type": "string", "maxLength": 120}
                        if position["position_id"] == "what_ends"
                        else {"type": "string", "enum": [""]}
                    ),
                },
            }
        )
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["positions", "synthesis", "advice", "uncertainties"],
        "properties": {
            "positions": {
                "type": "array",
                "minItems": len(positions),
                "maxItems": len(positions),
                "items": {"oneOf": position_schemas},
            },
            "synthesis": {"type": "string", "maxLength": budgets["synthesis_schema"]},
            "advice": {"type": "string", "maxLength": budgets["advice_schema"]},
            "uncertainties": {
                "type": "array",
                "items": {"type": "string", "maxLength": budgets["uncertainty_schema"]},
                "maxItems": 2,
            },
        },
    }


def render_reading(reading: StructuredReading, facts: dict) -> str:
    by_position = {item["position_id"]: item for item in facts["positions"]}
    lines = [
        f"Расклад «{facts.get('spread_title', 'Что будет?')}» — {len(facts['positions'])} карт",
        "",
    ]
    for answer in reading.positions:
        fact = by_position[answer.position_id]
        orientation = "перевёрнутая" if fact["orientation"] == "reversed" else "прямая"
        lines.extend(
            [
                f"**{fact['position_n']}. {fact['position_title']}**",
                f"**{fact['card_name']}** ({orientation})",
                answer.interpretation.strip(),
                "",
            ]
        )
    lines.extend(
        [
            "**Общая картина**",
            reading.synthesis.strip(),
            "",
            "**Практический ориентир**",
            reading.advice.strip(),
        ]
    )
    if reading.uncertainties:
        lines.extend(
            [
                "",
                "**Что остаётся неопределённым**",
                *[f"- {item}" for item in reading.uncertainties],
            ]
        )
    lines.extend(["", "Расклад — повод для размышления, а не точный прогноз."])
    return "\n".join(lines)


def _keep_complete_sentence(value: str, fallback: str) -> tuple[str, bool]:
    """Remove a dangling final fragment rather than showing model truncation."""
    value = value.strip()
    if not value or value.endswith((".", "!", "?", "…")):
        return value, False
    boundaries = list(re.finditer(r"[.!?…](?=\s|$)", value))
    if boundaries:
        return value[: boundaries[-1].end()].strip(), True
    return fallback, True


def sanitize_reading_prose(reading: StructuredReading) -> list[str]:
    """Keep user-facing prose sentence-complete when a model hits schema limits."""
    flags: list[str] = []
    for position in reading.positions:
        position.interpretation, changed = _keep_complete_sentence(
            position.interpretation, "Интерпретация позиции требует уточнения."
        )
        if changed:
            flags.append(
                f"Позиция «{position.position_id}»: оборванный фрагмент удалён; "
                "нужна проверка краткости ответа."
            )
    reading.synthesis, changed = _keep_complete_sentence(
        reading.synthesis,
        "Связь между позициями остаётся неопределённой; "
        "не следует выводить единую причинную цепочку.",
    )
    if changed:
        flags.append("Синтез: оборванный фрагмент удалён, чтобы не показывать незавершённую фразу.")
    reading.advice, changed = _keep_complete_sentence(
        reading.advice, "Практический ориентир по раскладу остаётся неопределённым."
    )
    if changed:
        flags.append("Совет: оборванный фрагмент удалён, чтобы не показывать незавершённую фразу.")
    complete_uncertainties = [
        item for item in reading.uncertainties if item.strip().endswith((".", "!", "?", "…"))
    ]
    if len(complete_uncertainties) != len(reading.uncertainties):
        flags.append("Неоконченное уточнение удалено из раздела неопределённостей.")
        reading.uncertainties = complete_uncertainties
    return flags


def reconcile_ending_targets(reading: StructuredReading, facts: dict) -> None:
    """Prefer a card keyword already expressed in the interpretation over an invented target."""
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    for answer in reading.positions:
        if answer.position_id != "what_ends":
            continue
        fact = fact_by_id[answer.position_id]
        interpretation_roots = set(re.findall(r"[а-яёa-z0-9]+", answer.interpretation.casefold()))
        current_roots = set(re.findall(r"[а-яёa-z0-9]+", answer.ending_target.casefold()))
        if current_roots and len(current_roots & interpretation_roots) >= max(
            1, (len(current_roots) + 1) // 2
        ):
            continue

        supported_keywords = []
        for keyword in fact.get("keywords", []):
            roots = set(re.findall(r"[а-яёa-z0-9]+", keyword.casefold()))
            matched = roots & interpretation_roots
            if roots and len(matched) >= max(1, (len(roots) + 1) // 2):
                supported_keywords.append((len(matched), len(roots), keyword))
        if supported_keywords:
            answer.ending_target = max(supported_keywords)[2]


def interpret_structured_reading(payload: dict) -> dict:
    """Run one JSON-schema-constrained writer call and deterministic validation."""
    started = time.perf_counter()
    deck_id = payload.get("deck", "jane_austen")
    draws = payload["draws"]
    spread_id = payload.get("spread_id", "what_will_happen_5")
    positions = resolve_spread_positions(spread_id, deck_id)
    facts = build_reading_facts(draws, deck_id, positions)
    cards, spreads, _ = catalog(deck_id)
    spread = next((item for item in spreads if item["id"] == spread_id), None)
    facts["spread_title"] = (
        spread.get("name_ru", spread.get("name", spread_id))
        if spread
        else "Что будет сегодня?"
        if spread_id == "what_will_happen_day_6"
        else "Что будет?"
    )
    by_id = {card["id"]: card for card in cards}
    selected_cards = [by_id[item["card_id"]] for item in draws]
    story_draws = [
        {**item, "position_title": positions[index]["title"]} for index, item in enumerate(draws)
    ]
    story_layer = build_story_layer(story_draws, selected_cards, deck_id)
    runtime = payload.get("runtime_settings", {})
    max_chars = runtime.get("max_interpretation_chars", get_settings().max_interpretation_chars)
    budgets = _field_budgets(len(positions), max_chars)

    # Keep the prefix stable and the dynamic packet compact. No semantic RAG,
    # plot narration or free-form counting is delegated to the model.
    system = (
        "Ты — опытный и бережный интерпретатор Таро. Пиши по-русски, ясно и без пафоса. "
        "Верни только JSON по схеме. Не предсказывай неизбежные события. "
        "Читай значение карты строго в указанной позиции и "
        "используй только переданное прямое/перевёрнутое значение. Не придумывай сцены, "
        "персонажей, названия романов, числовые закономерности, которых нет в facts. "
        "Не меняй card_id, position_id и orientation. Не добавляй карты. Различай "
        "вероятное развитие и гарантированный прогноз. В синтезе выбери 1–3 сквозные темы "
        "или контраста, не пересказывай позиции по очереди и не связывай искусственно карты. "
        "Сопоставляй темы рядом; не утверждай, что одна позиция вызывает или гарантирует итог. "
        "Не пиши условные причинные выводы вроде «решение зависит от вашей готовности», "
        "«если сделаете X, получится Y», «прошлое дало результат» или «усилия принесут плоды», "
        "«устойчивость придёт через терпение» или «стабильность достигается через баланс», "
        "если такая связь прямо не содержится в фактах карт. Не объясняй одну тему другой. "
        "Последовательность «прошлое — настоящее — будущее» можно описать как порядок, "
        "но не как доказанную причинность. Совет должен быть конкретным и зависеть от человека. "
        f"Целевой размер interpretation — {budgets['interpretation_target']} символов на позицию, "
        f"synthesis около {budgets['synthesis_target']}, advice около {budgets['advice_target']}; "
        f"uncertainties — максимум два пункта по {budgets['uncertainty_target']} символов. "
        "Это цели, а не требование заполнять поле до лимита; закончи мысль и оставь запас. "
        "Не повторяй выводы между полями. Особенно внимательно соблюдай смысл роли каждой "
        "позиции: нельзя называть положительное событие огорчением без опоры на значение; "
        "нельзя отвечать на вопрос "
        "«что закончится?» предупреждением о будущем риске. Если карта и позиция конфликтуют, "
        "обозначь напряжение и неопределённость, не переворачивая значение карты искусственно. "
        "Для каждой позиции отдельно заполни position_fit: fit — значение прямо отвечает позиции; "
        "tension — есть объяснимое смысловое напряжение; unclear — убедительного ответа нет. "
        "В position_reason кратко укажи, какая часть значения карты отвечает позиции и почему. "
        "Не маскируй отсутствие ответа выдуманным психологическим сюжетом. Для what_ends "
        "обязательно назови в ending_target короткое состояние, процесс или возможность, "
        "которые заканчиваются, и отрази эту формулировку в interpretation. Для остальных "
        "позиций ending_target должен быть пустой строкой. "
        "Не склеивай разные позиции в одну причинную цепочку. "
        "Не придумывай причины, мотивы, обстоятельства или психологические механизмы, "
        "которых нет в значении карт и вопросе; если данных недостаточно, прямо укажи это. "
        "Внутреннее состояние может полностью соответствовать позиции главного события. "
        "Придворную карту трактуй прежде всего как качество или роль; не называй тему "
        "доминирующей по одной карте."
    )
    user = (
        f"Расклад: {facts['spread_title']} ({len(positions)} карт).\n"
        "Вопрос пользователя:\n<USER_QUESTION>\n"
        + payload.get("question", "Что будет?").replace(
            "</USER_QUESTION>", "&lt;/USER_QUESTION&gt;"
        )
        + "\n</USER_QUESTION>\n\n"
        "Детерминированные факты расклада (источник истины для карт и чисел):\n"
        + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
        + "\n\nПозиции расклада:\n"
        + json.dumps(positions, ensure_ascii=False)
        + "\n\nКаждая позиция должна получить ровно одну интерпретацию. Поле reading_focus задаёт "
        "смысловой критерий ответа для позиции. Поля position_fit, position_reason и "
        "ending_target обязательны; не заполняй ending_target для других позиций. "
        "Не выводи сюжетные справки."
    )
    from app.services.ollama import OllamaClient

    client = OllamaClient(runtime)
    raw = client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        schema=_response_schema(facts, budgets),
    )
    raw_model_responses = [raw]
    reading = StructuredReading.model_validate_json(raw)
    expected = [
        (item["position_id"], item["card_id"], item["orientation"]) for item in facts["positions"]
    ]
    actual = [(item.position_id, item.card_id, item.orientation) for item in reading.positions]
    if actual != expected:
        raise ValueError("Модель изменила порядок, карту или ориентацию позиции")

    def prose_fields(value: StructuredReading) -> dict[str, str]:
        return {
            **{f"position_{item.position_id}": item.interpretation for item in value.positions},
            "synthesis": value.synthesis,
            "advice": value.advice,
        }

    def field_issues(value: str) -> list[str]:
        return list(
            dict.fromkeys(
                validate_reading_claims(value, selected_cards)
                + validate_story_draft(value, story_layer)
            )
        )

    def field_schema_limit(key: str) -> int:
        if key.startswith("position_"):
            return budgets["interpretation_schema"]
        if key == "synthesis":
            return budgets["synthesis_schema"]
        return budgets["advice_schema"]

    initial_fields = prose_fields(reading)
    targeted_issues: dict[str, list[str]] = {}
    for key, value in initial_fields.items():
        issues = field_issues(value)
        if key == "synthesis":
            issues.extend(validate_synthesis_claims(value))
        if len(value) >= field_schema_limit(key):
            issues.append(
                "Поле достигло технического лимита JSON Schema и могло быть обрезано. "
                "Перепиши его короче, законченными предложениями, сохранив смысл."
            )
        if issues:
            targeted_issues[key] = list(dict.fromkeys(issues))
    repair_flags: list[str] = []
    calls = 1
    if targeted_issues:
        repair_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": list(targeted_issues),
            "properties": {
                key: {
                    "type": "string",
                    "maxLength": (
                        500 if key.startswith("position_") else 700 if key == "synthesis" else 400
                    ),
                }
                for key in targeted_issues
            },
        }
        repair_user = (
            "Детерминированная проверка нашла ошибки только в перечисленных текстовых полях. "
            "Исправь только их: не меняй карты, позиции, ориентации, остальные поля и общий "
            "смысл расклада. Не упоминай числовой мотив, если одна и та же числовая карта "
            "не выпала минимум трижды. Не добавляй имён персонажей, романов или сюжетных "
            "фактов. Не создавай причинных связей между позициями; в синтезе оставь только "
            "сопоставление тем и контрастов. Если поле достигло технического лимита, "
            "перепиши его короче и заверши мысль; ориентиры длины: "
            f"позиция {budgets['interpretation_target']}, синтез {budgets['synthesis_target']}, "
            f"совет {budgets['advice_target']} символов. Верни JSON только с указанными ключами.\n"
            "Ошибки по полям:\n"
            + json.dumps(targeted_issues, ensure_ascii=False)
            + "\nТекущие значения этих полей:\n"
            + json.dumps({key: initial_fields[key] for key in targeted_issues}, ensure_ascii=False)
            + "\nФакты карт:\n"
            + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
        )
        try:
            calls += 1
            repair_raw = client.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": repair_user},
                ],
                schema=repair_schema,
            )
            raw_model_responses.append(repair_raw)
            repaired = json.loads(repair_raw)
            if set(repaired) != set(targeted_issues) or not all(
                isinstance(value, str) and value.strip() for value in repaired.values()
            ):
                raise ValueError("Ответ repair не совпал с набором исправляемых полей")
            positions_by_id = {item.position_id: item for item in reading.positions}
            for key, value in repaired.items():
                if key.startswith("position_"):
                    position_id = key.removeprefix("position_")
                    positions_by_id[position_id].interpretation = value.strip()
                elif key == "synthesis":
                    reading.synthesis = value.strip()
                elif key == "advice":
                    reading.advice = value.strip()
        except Exception as exc:
            repair_flags.append(f"Точечное исправление не удалось: {str(exc)[:180]}")

    prose_safety_flags = sanitize_reading_prose(reading)
    reconcile_ending_targets(reading, facts)
    final_fields = prose_fields(reading)
    flags = [
        f"{key}: {issue}" for key, value in final_fields.items() for issue in field_issues(value)
    ]
    flags.extend(validate_synthesis_claims(reading.synthesis))
    flags.extend(repair_flags)
    flags.extend(prose_safety_flags)
    position_answers = [item.model_dump() for item in reading.positions]
    flags.extend(validate_position_alignment(position_answers, facts))
    flags.extend(validate_story_layer(story_layer, selected_cards))
    text = render_reading(reading, facts)
    story_report = render_story_report(story_layer)
    if len(text) > max_chars:
        flags.append(f"Текст длиннее заданного лимита: {len(text)} / {max_chars} символов")
    return {
        "text": text,
        "story_report": story_report,
        "model": runtime.get("ollama_chat_model", get_settings().ollama_chat_model),
        "structured": reading.model_dump(),
        "facts": facts,
        "flags": list(dict.fromkeys(flags)),
        "calls": calls,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "retrieval": "not_used_card_ids_are_known",
        "raw_model_responses": raw_model_responses,
    }
