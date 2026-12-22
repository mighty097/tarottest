"""One-call structured reading pipeline for controlled experiments.

The model interprets supplied facts; Python owns card identity, positions,
orientation, arithmetic, canonical story references and final rendering.
"""

import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import get_settings
from app.services import reading_facts_reference as v2_reference
from app.services.catalog import catalog
from app.services.reading_validation import (
    validate_distribution_claims,
    validate_position_alignment,
    validate_position_causal_claims,
    validate_reading_claims,
    validate_synthesis_claims,
)
from app.services.story_evidence import (
    build_story_layer,
    render_story_report,
    validate_story_draft,
    validate_story_layer,
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@lru_cache(maxsize=1)
def _v2_data() -> dict:
    return v2_reference.load_data(DATA_DIR)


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
        for term in ("что порадует", "что радует", "принесёт радость", "принесет радость")
    ):
        additions.append(
            "Обязательно объясни, какая конкретная сторона карты может порадовать, "
            "принести пользу, облегчение или удовлетворение. Перевёрнутая карта не отменяет "
            "позитивную роль позиции: ищи конструктивный смысл, например снижение давления "
            "или восстановление ресурса, но не выдумывай его вопреки значению карты. "
            "Одного перечисления усталости, страха или сомнений недостаточно."
        )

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
    if (
        "что помогает" in normalized
        or "сильная сторона" in normalized
        or re.search(r"ресурс", title.casefold())
    ):
        additions.append(
            "Если значение содержит ресурс или поддержку, назови их прямо. Если карта показывает "
            "только слабость или риск и не содержит позитивной опоры, не называй эту слабость "
            "тем, что помогает: сформулируй конкретный конструктивный шаг, который позволит "
            "не повторять описанный перекос (например, замечать чужое влияние, не подавлять "
            "чувства и принимать решение самостоятельно). Не утверждай, что этот навык уже есть."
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


def _position_response_contract(title: str) -> str:
    """Define the direct answer a position requires before adding nuance."""
    value = title.casefold().replace("ё", "е")
    if any(token in value for token in ("что помогает", "ресурс", "сильная сторона")):
        return (
            "Назови конкретный ресурс, поддержку или уже доступную сильную сторону. Если "
            "значение карты не содержит позитивной опоры, назови конструктивный шаг, который "
            "поможет нейтрализовать описанный риск; не представляй саму слабость как ресурс."
        )
    if any(token in value for token in ("что мешает", "препятствие", "риск", "что вас разделяет")):
        return (
            "Назови конкретную помеху, ограничение или источник дистанции; если его нет "
            "в значении карты, не выдумывай."
        )
    if "что вас объединяет" in value:
        return "Назови реальную общую точку, связь или то, что сближает стороны."
    if any(token in value for token in ("что порадует", "что радует", "принесет радость")):
        return "Назови конкретную пользу, облегчение или приятную сторону карты."
    if any(token in value for token in ("что огорчит", "что расстроит")):
        return "Назови конкретную трудность или напряжение, которое следует из значения карты."
    if any(token in value for token in ("что начнется", "что начнётся", "начало")):
        return "Опиши процесс, состояние или тему, которая может начаться; не заменяй это советом."
    if any(token in value for token in ("что закончится", "что завершится", "завершение")):
        return (
            "Назови состояние, процесс или тему, которая подходит к завершению; "
            "не придумывай причины."
        )
    if any(token in value for token in ("совет", "следующий шаг", "что делать", "как поступить")):
        return "Дай практический шаг или подход, прямо вытекающий из значения карты."
    if any(token in value for token in ("прошлое", "что привело", "корни ситуации")):
        return (
            "Опиши предшествующий контекст или опыт, но не объявляй его "
            "доказанной причиной настоящего."
        )
    if any(token in value for token in ("итог", "результат", "перспектива", "будущее", "к чему")):
        return "Опиши вероятную тенденцию или возможный результат без обещания и гарантии."
    month_tokens = (
        "январ", "феврал", "март", "апрел", "мая", "июн", "июл", "август",
        "сентябр", "октябр", "ноябр", "декабр",
    )
    if any(token in value for token in month_tokens):
        return (
            "Опиши состояние или тенденцию этого месяца именно в сфере вопроса "
            "пользователя, а не инструкцию, что ему делать."
        )
    return (
        "Дай прямой ответ на вопрос позиции, сохраняя центральное значение карты "
        "и предмет вопроса пользователя."
    )


def _core_claim_from_keywords(keywords: list[str], card_name: str) -> str:
    """Use curated deck keywords for the bold thesis instead of model-invented prose."""
    clean = [str(item).strip().rstrip(".!?;,") for item in keywords if str(item).strip()]
    if len(clean) >= 2:
        return " и ".join(clean[:2])[:65]
    if clean:
        return clean[0][:65]
    return card_name[:65]


def _is_supported_parallel_phrase(excerpt: str, verified_meaning: str) -> bool:
    """Avoid critic false positives when a neutral phrase restates listed card features."""
    normalized = excerpt.casefold().replace("ё", "е")
    if re.search(
        r"из-за|потому что|так как|привел[аои]?\s+к|приводит\s+к|"
        r"требу\w*|необходим\w*|прид[её]тся|нужно|заставля\w*|"
        r"вызвал[аои]?|становится\s+причиной|когда\s+начатое",
        normalized,
    ):
        return False
    stop_words = {
        "карта", "может", "могут", "будет", "будут", "этот", "этого", "один",
        "одна", "одной", "такой", "такая", "такое", "который", "которая", "которые",
        "среди", "возможных", "проявлений", "пользователя", "ситуации", "позиции",
    }
    excerpt_terms = {
        item for item in re.findall(r"[а-яё]{5,}", normalized) if item not in stop_words
    }
    meaning_terms = {
        item
        for item in re.findall(r"[а-яё]{5,}", verified_meaning.casefold().replace("ё", "е"))
        if item not in stop_words
    }
    return len(excerpt_terms & meaning_terms) >= 2


def resolve_spread_positions(
    spread_id: str | None,
    deck_id: str = "jane_austen",
    *,
    clarifier: bool = False,
) -> list[dict]:
    """Resolve a supported catalog spread into stable structured position IDs."""
    if spread_id == "what_will_happen_day_6":
        resolved = [dict(item) for item in WHAT_WILL_HAPPEN_DAY_POSITIONS]
    elif spread_id in (None, "what_will_happen_5"):
        resolved = [dict(item) for item in WHAT_WILL_HAPPEN_POSITIONS]
    else:
        _, spreads, _ = catalog(deck_id)
        spread = next((item for item in spreads if item["id"] == spread_id), None)
        if spread is None or not spread.get("selectable", True):
            raise ValueError(f"Неизвестная или недоступная схема расклада: {spread_id}")
        source_positions = spread.get("positions", [])
        if not 1 <= len(source_positions) <= 14:
            raise ValueError("Поддерживаются схемы от 1 до 14 карт")
        if [item.get("n") for item in source_positions] != list(
            range(1, len(source_positions) + 1)
        ):
            raise ValueError("Позиции схемы должны идти подряд от единицы")
        resolved = [
            {
                "n": item["n"],
                "id": f"position_{item['n']}",
                "title": item["title"],
                "meaning": item.get("meaning", ""),
                "reading_focus": _position_reading_focus(item["title"], item.get("meaning", "")),
            }
            for item in source_positions
        ]

    if clarifier:
        spec = _v2_data()["spec"]["clarifier"]
        resolved.append(
            {
                "n": len(resolved) + 1,
                "id": "clarifier",
                "title": spec["title"],
                "meaning": spec["meaning"],
                "reading_focus": spec["meaning"],
            }
        )
    if len(resolved) > 14:
        raise ValueError("С учётом уточняющей карты допускается не более 14 карт")
    return resolved


def resolve_clarifier_position(n: int) -> dict:
    clarifier = _v2_data()["spec"]["clarifier"]
    return {
        "n": n,
        "id": "clarifier",
        "title": clarifier["title"],
        "meaning": clarifier["meaning"],
        "reading_focus": clarifier["meaning"],
    }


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
            "облегчение или удовлетворение. Начни с самой приятной стороны карты: "
            "не называй радостью «необходимость», «трудность» или «нерешительность», "
        "если польза заключается в паузе, ясности или возможности спокойно выбрать. "
        "Например, для карты выбора и равновесия назови «спокойствие и возможность "
        "взвесить варианты», а не саму нерешительность."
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
            "Не подменяй прямое значение перевёрнутым. Если карта прямо описывает давление, "
            "потерю контроля или конфликт, это соответствует позиции и само по себе "
            "не означает tension."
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
            "учитывай точное значение карты. Трудная или перевёрнутая карта, описывающая "
            "начинающийся дисбаланс, спешку или напряжение, соответствует этой позиции; "
            "не ставь tension только из-за отрицательного тона."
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
            "Выбери один объект завершения из значения карты и прямо назови его в interpretation. "
            "Используй формулировку, которую можно подтвердить словами meaning или keywords "
            "этой карты; не придумывай новый объект завершения из общего контекста. "
            "Первое предложение прямо назови в форме «заканчивается [объект]», затем "
            "можешь раскрыть этот смысл ещё одним-двумя предложениями без новых причин "
            "и без совета. Не перечисляй несколько альтернатив; не добавляй страхи, "
            "повторяющиеся мысли или конкретные обстоятельства, если их нет в значении карты."
        ),
    },
]


class StructuredPosition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    position_id: str
    card_id: str
    orientation: Literal["upright", "reversed"]
    core_claim: str = Field(default="", min_length=8, max_length=65)
    position_answer: str = Field(default="", min_length=80, max_length=260)
    interpretation: str = Field(default="", min_length=1, max_length=700)
    position_fit: Literal["fit", "tension", "unclear"]
    # Legacy fields remain parseable for old stored samples, but are not requested from the model.
    position_reason: str = ""
    ending_target: str = ""

    @model_validator(mode="after")
    def compose_interpretation(self) -> "StructuredPosition":
        if self.core_claim and self.position_answer:
            parts = [
                f"**{self.core_claim.strip().rstrip('.!?')}**",
                self.position_answer.strip(),
            ]
            self.interpretation = " ".join(part for part in parts if part)
        elif self.core_claim:
            raise ValueError("core_claim нельзя задавать без position_answer")
        return self


class StructuredReading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    positions: list[StructuredPosition] = Field(min_length=1, max_length=14)
    synthesis_positions: list[str] = Field(default_factory=list, max_length=3)
    synthesis: str = Field(default="", min_length=1, max_length=900)
    advice: str = Field(min_length=1, max_length=400)
    uncertainties: list[Annotated[str, Field(max_length=180)]] = Field(
        default_factory=list, max_length=2
    )

    def _compose_synthesis(self) -> None:
        if self.synthesis_positions:
            if not 2 <= len(self.synthesis_positions) <= 3:
                raise ValueError("Для синтеза нужно выбрать две или три позиции")
            by_id = {item.position_id: item for item in self.positions}
            if len(set(self.synthesis_positions)) != len(self.synthesis_positions) or any(
                item not in by_id for item in self.synthesis_positions
            ):
                raise ValueError("Синтез ссылается на повторную или неизвестную позицию")
            themes = [by_id[item].core_claim for item in self.synthesis_positions]
            if all(themes):
                if len(themes) == 2:
                    self.synthesis = (
                        f"В раскладе соседствуют темы «{themes[0]}» и «{themes[1]}»."
                    )
                else:
                    self.synthesis = (
                        f"В раскладе соседствуют темы «{themes[0]}», «{themes[1]}» "
                        f"и «{themes[2]}»."
                    )
    @model_validator(mode="after")
    def compose_synthesis(self) -> "StructuredReading":
        self._compose_synthesis()
        return self


def build_reading_facts(
    draws: list[dict],
    deck_id: str = "jane_austen",
    positions: list[dict] | None = None,
    *,
    spread_id: str | None = None,
    clarifier: bool = False,
) -> dict:
    """Build model context and all code-owned facts from the v2 card data."""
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

    reference_facts = None
    if spread_id and spread_id != "what_will_happen_day_6" and spread_id in _v2_data()["spreads"]:
        reference_facts = v2_reference.build_reading_facts(
            _v2_data(),
            spread_id,
            [
                {"card_id": item["card_id"], "reversed": bool(item.get("reversed", False))}
                for item in draws
            ],
            clarifier=clarifier,
        )
    reference_rows = reference_facts["positions"] if reference_facts else []
    selected = []
    for index, (item, position) in enumerate(zip(draws, positions, strict=True)):
        card = by_id[item["card_id"]]
        reversed_card = bool(item.get("reversed", False))
        orientation_key = "reversed" if reversed_card else "upright"
        reference_row = reference_rows[index] if reference_rows else {}
        selected.append(
            {
                "position_n": position["n"],
                "position_id": position["id"],
                "position_title": position["title"],
                "position_focus": (
                    position.get("reading_focus") or position.get("meaning") or position["title"]
                ),
                "response_contract": _position_response_contract(position["title"]),
                "card_id": card["id"],
                "card_name": card["name_ru"],
                "orientation": "reversed" if reversed_card else "upright",
                "meaning": card.get("meaning_reversed" if reversed_card else "meaning_upright")
                or "Специальное значение не заполнено в датасете.",
                "model_context": reference_row.get("model_context")
                or (card.get("model_context") or {}).get(orientation_key, ""),
                "art_line": reference_row.get("art_line", card.get("art_line")),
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

    raw_counts = (
        reference_facts["counts"]
        if reference_facts
        else v2_reference._count(
            [by_id[item["card_id"]] for item in draws],
            ["reversed" if item.get("reversed") else "upright" for item in draws],
        )
    )
    background, motifs = (
        (reference_facts["background"], reference_facts["motifs"])
        if reference_facts
        else v2_reference._background(raw_counts, _v2_data()["spec"])
    )
    rank_counts = raw_counts["ranks"]
    suit_counts = raw_counts["suits"]
    return {
        "deck": deck_id,
        "positions": selected,
        "counts": {
            "total": raw_counts["total"],
            "majors": raw_counts["majors"],
            "minors": raw_counts["minors"],
            "courts": raw_counts["courts"],
            "numeric": raw_counts["numeric"],
            "ranks": dict(rank_counts),
            "major_arcana": raw_counts["majors"],
            "reversed": sum(item["orientation"] == "reversed" for item in selected),
            "suits": dict(suit_counts),
            "pip_numbers": {int(number): count for number, count in rank_counts.items()},
            "strong_repeated_number_motifs": {
                str(motif["key"]): motif["count"] for motif in motifs if motif["type"] == "rank"
            },
        },
        "background": background,
        "motifs": motifs,
    }


def _field_budgets() -> dict[str, int]:
    """Use v2 per-field limits; total draft size remains a soft warning."""
    limits = _v2_data()["spec"]["limits"]
    interpretation_limit = limits["position_chars"]
    synthesis_limit = limits["synthesis_chars"]
    advice_limit = limits["advice_chars"]
    return {
        "interpretation_target": int(interpretation_limit * 0.88),
        "interpretation_schema": interpretation_limit,
        "synthesis_target": int(synthesis_limit * 0.88),
        "synthesis_schema": synthesis_limit,
        "advice_target": int(advice_limit * 0.88),
        "advice_schema": advice_limit,
    }


def _response_schema(facts: dict, budgets: dict[str, int] | None = None) -> dict:
    positions = facts["positions"]
    budgets = budgets or _field_budgets()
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
                    "position_answer",
                    "position_fit",
                ],
                "properties": {
                    "position_id": {"type": "string", "enum": [position["position_id"]]},
                    "card_id": {"type": "string", "enum": [position["card_id"]]},
                    "orientation": {"type": "string", "enum": [position["orientation"]]},
                    "position_answer": {
                        "type": "string",
                        "minLength": 80,
                        "maxLength": 260,
                    },
                    "position_fit": {"type": "string", "enum": ["fit", "tension", "unclear"]},
                },
            }
        )
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["positions", "synthesis_positions", "advice"],
        "properties": {
            "positions": {
                "type": "array",
                "minItems": len(positions),
                "maxItems": len(positions),
                "items": {"oneOf": position_schemas},
            },
            "synthesis_positions": {
                "type": "array",
                "minItems": 2,
                "maxItems": 3,
                "uniqueItems": True,
                "items": {
                    "type": "string",
                    "enum": [item["position_id"] for item in positions],
                },
            },
            "advice": {
                "type": "string",
                "minLength": 1,
                "maxLength": budgets["advice_schema"],
            },
        },
    }


def render_reading(
    reading: StructuredReading,
    facts: dict,
    *,
    user_name: str = "",
    signature: str = "",
) -> tuple[str, list[str]]:
    """Return editable plain text and escaped Telegram HTML chunks."""
    by_position = {item["position_id"]: item for item in facts["positions"]}
    plain = [
        f"Расклад «{facts.get('spread_title', 'Что будет?')}» — {len(facts['positions'])} карт"
    ]
    render_facts = {
        "spread": {"name_ru": facts.get("spread_title", "Что будет?")},
        "positions": [],
        "background": facts.get("background", []),
    }
    position_texts: dict[str, str] = {}
    render_response = {
        "positions": position_texts,
        "synthesis": reading.synthesis,
        "advice": reading.advice,
    }
    for answer in reading.positions:
        fact = by_position[answer.position_id]
        reversed_card = fact["orientation"] == "reversed"
        orientation = "перевёрнутая" if reversed_card else "прямая"
        plain.extend(
            [
                "",
                f"{fact['position_n']}. {fact['position_title']}",
                f"{fact['card_name']} ({orientation})",
                re.sub(r"\*\*(.+?)\*\*", r"\1", answer.interpretation.strip()),
            ]
        )
        if fact.get("art_line"):
            plain.append(fact["art_line"])
        key = f"pos_{fact['position_n']}"
        render_facts["positions"].append(
            {
                "key": key,
                "n": fact["position_n"],
                "title": fact["position_title"],
                "card_name": fact["card_name"],
                "reversed": reversed_card,
                "art_line": fact.get("art_line") or "",
            }
        )
        position_texts[key] = answer.interpretation
    plain.extend(
        [
            "",
            "Общая картина",
            reading.synthesis.strip(),
            "",
            "Практический ориентир",
            reading.advice.strip(),
        ]
    )
    if facts.get("background"):
        plain.extend(["", "Фон расклада", *facts["background"]])
    disclaimer = "Расклад — повод для размышления, а не прогноз."
    plain.extend(["", disclaimer])
    def normalize_tail(value: str) -> str:
        return value.strip().rstrip(".!?… ").casefold()

    if signature and normalize_tail(signature) != normalize_tail(disclaimer):
        plain.append(signature)
    html_chunks = v2_reference.render_reading(
        render_facts,
        render_response,
        user_name=user_name or None,
        signature=signature,
        limit=_v2_data()["spec"]["limits"]["telegram_message_chars"],
    )
    return "\n".join(plain), html_chunks


def _keep_complete_sentence(value: str, fallback: str) -> tuple[str, bool]:
    """Remove a dangling final fragment rather than showing model truncation."""
    value = value.strip()
    if not value or value.endswith((".", "!", "?", "…")):
        return value, False
    boundaries = list(re.finditer(r"[.!?…](?=\s|$)", value))
    if boundaries:
        return value[: boundaries[-1].end()].strip(), True
    return fallback, True


def validate_position_completeness(value: str) -> list[str]:
    """Reject a bare thesis/fragment before it can silently become a placeholder."""
    normalized = value.strip()
    if re.fullmatch(r"\*\*[^*]{3,180}\*\*[.!?…]?", normalized):
        return [
            "Трактовка состоит только из выделенного тезиса без объяснения. "
            "После тезиса добавь минимум два полных предложения о значении карты в этой позиции."
        ]
    if not normalized.endswith((".", "!", "?", "…")):
        return [
            "Трактовка позиции не заканчивается законченным предложением. "
            "Сохрани тезис и раскрой его полными фразами."
        ]
    return []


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
    spread = payload.get("spread") or {}
    spread_id = payload.get("spread_id") or spread.get("id") or spread.get("spread_id")
    clarifier = bool(payload.get("clarifier", False))
    if payload.get("positions"):
        positions = [
            {
                "n": item["n"],
                "id": f"position_{item['n']}",
                "title": item["title"],
                "meaning": item.get("meaning", ""),
                "reading_focus": _position_reading_focus(item["title"], item.get("meaning", "")),
            }
            for item in payload["positions"]
        ]
        if clarifier:
            positions.append(resolve_clarifier_position(len(positions) + 1))
    else:
        positions = resolve_spread_positions(
            spread_id or "what_will_happen_5", deck_id, clarifier=clarifier
        )
    facts = build_reading_facts(
        draws,
        deck_id,
        positions,
        spread_id=spread_id if spread_id in _v2_data()["spreads"] else None,
        clarifier=clarifier,
    )
    cards, spreads, _ = catalog(deck_id)
    spread_record = next((item for item in spreads if item["id"] == spread_id), None)
    facts["spread_title"] = (
        spread_record.get("name_ru", spread_record.get("name", spread_id))
        if spread_record
        else spread.get("name_ru") or spread.get("name") or payload.get("spread_name")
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
    budgets = _field_budgets()

    # Prompt keeps style guidance separate from code-owned counts, motifs, story attribution and
    # renderer-only fields stay in Python and are not serialized for the model.
    system = (DATA_DIR / "system_prompt_ru.md").read_text(encoding="utf-8").strip()
    system += (
        "\n\nВерни JSON по схеме приложения. Для каждой позиции укажи position_id, card_id, "
        "orientation, position_answer и position_fit (fit/tension/unclear). "
        "Python сформирует короткий выделенный тезис из первых проверенных keywords карты. "
        "position_answer — одно или два законченных предложения (80–260 символов): первое "
        "прямо отвечает response_contract и связывает центральное значение с вопросом; "
        "второе добавляй только ради отдельного точного нюанса из verified_meaning. "
        "Если одного полного предложения достаточно, остановись; не добавляй объём ради объёма. "
        "Не повторяй тезис другими словами и не своди трактовку к словарной подписи. "
        "Не помещай в эти поля причинную историю, мотивы или новые факты. "
        "Если verified_meaning перечисляет несколько признаков через двоеточие или точку с "
        "запятой, сохраняй их как соседние проявления: не добавляй «потому что», «поэтому» или "
        "«так как», если сама связь прямо не указана. Например, «идея откладывается, мотивация "
        "гаснет» не означает автоматически, что одно вызвало другое; «благополучие держится "
        "на чужих ресурсах; независимость под вопросом» лучше передать через точку с запятой, "
        "а не через «поэтому». Не превращай риск или рекомендацию в причину другого признака. "
        "position_fit — только краткий сигнал для администратора, "
        "а не доказательство корректности. "
        "Ставь fit, если интерпретация отвечает роли позиции, даже если значение карты трудное "
        "или перевёрнутое; tension — только при реальном конфликте смысла карты и роли; "
        "unclear — если карта не даёт пригодного ответа. Не путай отрицательный тон карты "
        "с несоответствием позиции. Для препятствия назови конкретную помеху из значения карты "
        "либо прямо скажи, что явного препятствия не видно. Для цели назови направление или "
        "желаемое качество; для совета — практический шаг. "
        "Для позиции «Что помогает», если значение содержит только слабость или риск, не "
        "пиши «вам мешает X» и не называй эту слабость ресурсом. Назови конструктивный шаг, "
        "который поможет нейтрализовать риск: например, замечать чужое влияние, не подавлять "
        "чувства и принимать решение самостоятельно. Не утверждай, что этот навык уже есть. "
        "В раскладе Да/Нет начни интерпретацию с явного результата: «скорее да», «скорее нет», "
        "«зависит от условий» или «пока неясно». Если yes_no отсутствует или равен maybe, "
        "не давай категоричного ответа. У перевёрнутой карты yes_no не является надёжным "
        "сигналом полярности: допускается только осторожный вероятностный вывод. "
        "Не добавляй position_reason, ending_target или список неопределённостей. "
        "Вместо свободного текста синтеза верни synthesis_positions: выбери ровно 2–3 "
        "position_id из этого расклада, чьи центральные значения лучше всего отражают его темы. "
        "Не создавай новые формулировки, причины или выводы: Python соберёт синтез из проверенных "
        "ключевых слов выбранных карт. "
        "Не меняй порядок и идентификаторы. "
        "Для каждой позиции одновременно соблюдай три опоры: вопрос пользователя, точная роль "
        "позиции и проверенное значение карты. Первое предложение должно верно передавать "
        "verified_meaning; дальнейшее раскрытие не может подменять его соседним или более узким "
        "сюжетом. Вопрос пользователя задаёт предмет трактовки: например, если вопрос об обучении, "
        "месячные позиции должны описывать этапы или состояния именно подхода к обучению. "
        "Поле response_contract задаёт обязательную функцию позиции: первое предложение должно "
        "дать именно такой ответ, а не только пересказать значение карты. "
        "В описательных позициях не заменяй ответ советом; рекомендации оставляй для advice, "
        "кроме позиций, прямо сформулированных как совет или следующий шаг. Не утверждай, что "
        "событие уже произошло или обязательно произойдёт: символическая тема не является "
        "подтверждённым фактом. "
        "Не пиши телеграфно, но и не растягивай текст. position_answer — одно или два "
        "законченных предложения; второе добавляй только ради отдельного нюанса, прямо "
        "подтверждённого значением карты. Не повторяй одну мысль. "
        "Не выдумывай конкретные события, людей, причины, мотивы или обстоятельства. "
        "Вероятностные слова не делают выдуманную деталь допустимой: не приписывай прошлому "
        "пользователя конкретные поступки или последствия, если их нет во входных данных. "
        "В позиции «Прошлое» описывай возможный контекст карты, а не доказанную причину "
        "настоящего: «могла проявляться рутина» точнее, чем «процесс застревал и создал "
        "нынешнюю проблему». В позиции «Будущее» говори о тенденции, не о гарантированном "
        "событии. "
        "Не превращай соседние элементы verified_meaning или keywords в причину и следствие: "
        "если карта перечисляет задержки и разочарование, это параллельные признаки, а не "
        "доказательство, что одно вызвало другое. Не связывай их словами «из-за», «так как», "
        "«потому что» или «поэтому», если сама формулировка значения прямо не задаёт причину. "
        "Если карта перечисляет новости, поездки и быстрые решения, можно сказать: "
        "«возможен более быстрый темп, сопровождаемый новостями и быстрыми решениями»; "
        "не превращай их в обязательные действия пользователя. "
        "Не превращай ключевое слово в установленный факт о пользователе: если «недостаток "
        "предусмотрительности» есть только в keywords, но не в verified_meaning, не утверждай, "
        "что пользователь именно так поступал; опирайся на основное значение карты. "
        "Не связывай значение карты с конкретной причиной фразами «что создало напряжение», "
        "«из-за этого», «ключ к успеху лежит в», «путь к результату»; не обещай «вас ждёт "
        "прорыв» или что неясности обязательно прояснятся. Опиши символическую тенденцию "
        "без выдуманной истории и гарантии. "
        "Не используй категоричное «произойдёт/станет» там, где карта даёт только тенденцию. "
        "Никакой Markdown/HTML-разметки в этих трёх полях. "
        f"Ориентиры длины: позиция {budgets['interpretation_target']}, "
        f"совет {budgets['advice_target']} символов."
    )
    if payload.get("personalization_enabled"):
        system += (
            "\nПерсональная история — только добровольно включённый контекст предпочтений. "
            "Она не является доказательством, не предсказывает исход и не должна менять "
            "значения карт или факты текущего расклада. Повторяющаяся широкая тема может помочь "
            "сохранить контекст разговора, а оценки — мягко настроить тон и практическую подачу. "
            "Не выводи из истории биографические факты, не переноси прошлые трактовки и не "
            "утверждай, что прошлые расклады подтверждают нынешний."
        )
    writer_facts = {
        "spread_title": facts["spread_title"],
        "timeframe": spread.get("timeframe"),
        "positions": [
            {
                "position_id": item["position_id"],
                "position_n": item["position_n"],
                "position_title": item["position_title"],
                "position_focus": item["position_focus"],
                "response_contract": item["response_contract"],
                "card_id": item["card_id"],
                "card_name": item["card_name"],
                "orientation": item["orientation"],
                "verified_meaning": item["meaning"],
                "verified_keywords": item["keywords"],
                "model_context": item["model_context"],
                **({"yes_no": item["yes_no"]} if item.get("yes_no") else {}),
            }
            for item in facts["positions"]
        ],
        "background": facts["background"],
    }
    question = str(payload.get("question", "Что будет?")).strip()
    user = (
        f"Расклад: {facts['spread_title']} ({len(positions)} карт).\n"
        + (
            f"Заданный пользователем период: {spread['timeframe']}. Учитывай его как временные "
            "рамки вопроса, но не обещай конкретные события и не выдавай вероятности за гарантии.\n"
            if spread.get("timeframe")
            else ""
        )
        + "Вопрос пользователя:\n<USER_QUESTION>\n"
        + question.replace("<", "&lt;").replace(">", "&gt;")
        + "\n</USER_QUESTION>\n\n"
        "Данные для интерпретации (счёт и сюжетные сведения сюда не входят):\n"
        "Фон расклада — готовая справочная формулировка, если порог сработал.\n"
        + json.dumps(writer_facts, ensure_ascii=False, separators=(",", ":"))
    )
    history = payload.get("personalization_history") or []
    if payload.get("personalization_enabled") and history:
        history_lines = []
        for entry in history[:5]:
            card_names = [
                f"{by_id[item['card_id']]['name_ru']}"
                f" ({'перевёрнутая' if item.get('orientation') == 'reversed' else 'прямая'})"
                for item in entry.get("cards", [])
                if item.get("card_id") in by_id
            ]
            rating = {
                "matched": "совпало по самооценке пользователя",
                "partially": "частично совпало по самооценке пользователя",
                "not_matched": "не совпало по самооценке пользователя",
                "not_provided": "оценка не оставлена",
            }.get(entry.get("feedback", "not_provided"), "оценка не оставлена")
            history_lines.append(
                f"{entry.get('date', '')}: тема {entry.get('topic', 'не указана')}; "
                f"{entry.get('spread', 'расклад')}; "
                f"карты: {', '.join(card_names)}; обратная связь: {rating}."
            )
        user += (
            "\n\nДобровольно сохранённый краткий контекст прошлых раскладов "
            "(широкая тема, схема, карты и самооценка; не использовать как доказательство "
            "и не переносить прошлые выводы):\n"
            + "\n".join(history_lines)
        )
    hint = str(payload.get("hint", "")).strip()
    if hint:
        safe_hint = hint.replace("<", "&lt;").replace(">", "&gt;")
        user += (
            "\n\nДополнительное пожелание ведущего (редакторская подсказка, "
            "не источник новых фактов):\n<ADMIN_HINT>\n" + safe_hint + "\n</ADMIN_HINT>"
        )
    from app.services.ollama import OllamaClient

    client = OllamaClient(runtime)
    writer_messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    raw = client.chat(
        writer_messages,
        schema=_response_schema(facts, budgets),
    )
    raw_model_responses = [raw]
    writer_trace = (
        [{"model": runtime.get("ollama_chat_model"), "messages": writer_messages, "response": raw}]
        if runtime.get("capture_audit_trace")
        else []
    )
    reading = StructuredReading.model_validate_json(raw)
    expected = [
        (item["position_id"], item["card_id"], item["orientation"]) for item in facts["positions"]
    ]
    actual = [(item.position_id, item.card_id, item.orientation) for item in reading.positions]
    if actual != expected:
        raise ValueError("Модель изменила порядок, карту или ориентацию позиции")
    composition_facts = {item["position_id"]: item for item in facts["positions"]}
    for answer in reading.positions:
        if answer.position_answer.strip():
            card_facts = composition_facts[answer.position_id]
            answer.core_claim = _core_claim_from_keywords(
                card_facts["keywords"], card_facts["card_name"]
            )
            answer.interpretation = f"**{answer.core_claim}** {answer.position_answer.strip()}"
    reading._compose_synthesis()

    def prose_fields(value: StructuredReading) -> dict[str, str]:
        return {
            **{f"position_{item.position_id}": item.interpretation for item in value.positions},
            "synthesis": value.synthesis,
            "advice": value.advice,
        }

    def field_issues(value: str) -> list[str]:
        return validate_story_draft(value, story_layer)

    def field_schema_limit(key: str) -> int:
        if key.startswith("position_"):
            return budgets["interpretation_schema"]
        if key == "synthesis":
            return budgets["synthesis_schema"]
        return budgets["advice_schema"]

    # Production request builders pass the configured critic explicitly. Keeping
    # direct/unit callers opt-in avoids silently adding model calls to offline tools.
    audit_model = str(runtime.get("ollama_audit_model", "")).strip()
    audit_metrics: list[dict] = []
    audit_attempts = 0
    audit_failures: list[str] = []
    audit_trace: list[dict] = []
    repair_trace: list[dict] = []

    def independent_audit(value: StructuredReading) -> dict[str, list[dict]]:
        """Use a separate model as a semantic critic; deterministic rules remain authoritative."""
        nonlocal audit_attempts
        writer_model = str(
            runtime.get("ollama_chat_model", get_settings().ollama_chat_model)
        ).strip()
        if not audit_model:
            return {}
        if audit_model == writer_model:
            audit_failures.append(
                "Независимый смысловой аудит пропущен: модель проверяющего не задана "
                "или совпадает с моделью автора."
            )
            return {}
        field_keys = [f"position_{item.position_id}" for item in value.positions]
        field_keys.extend(["synthesis", "advice"])
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["issues"],
            "properties": {
                "issues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "field",
                            "kind",
                            "confidence",
                            "excerpt",
                            "basis",
                            "reason",
                            "suggested_rewrite",
                        ],
                        "properties": {
                            "field": {"type": "string", "enum": field_keys},
                            "kind": {
                                "type": "string",
                                "enum": [
                                    "position_mismatch",
                                    "wrong_card_meaning",
                                    "orientation_conflict",
                                    "unsupported_claim",
                                    "causal_overreach",
                                    "other",
                                ],
                            },
                            "confidence": {"type": "string", "enum": ["high", "medium"]},
                            "excerpt": {"type": "string", "maxLength": 220},
                            "basis": {"type": "string", "maxLength": 220},
                            "reason": {"type": "string", "maxLength": 360},
                            "suggested_rewrite": {"type": "string", "maxLength": 700},
                        },
                    },
                }
            },
        }
        audit_input = {
            "question": question,
            "spread": facts["spread_title"],
            "verified_positions": [
                {
                    "field": f"position_{item.position_id}",
                    "position": facts_by_id[item.position_id]["position_title"],
                    "position_focus": facts_by_id[item.position_id]["position_focus"],
                    "response_contract": facts_by_id[item.position_id]["response_contract"],
                    "card": facts_by_id[item.position_id]["card_name"],
                    "orientation": facts_by_id[item.position_id]["orientation"],
                    "verified_meaning": facts_by_id[item.position_id]["meaning"],
                    "verified_keywords": facts_by_id[item.position_id]["keywords"],
                    "interpretation": item.interpretation,
                }
                for item in value.positions
            ],
            "synthesis": value.synthesis,
            "advice": value.advice,
            "story_evidence": [
                {
                    "card_id": item["card_id"],
                    "card_name": item["card_name"],
                    "novel": item.get("novel"),
                    "scene_attribution": item.get("scene"),
                    "verified_facts": [
                        {
                            "fact": fact.get("fact_ru"),
                            "scope": fact.get("interpretive_scope_ru"),
                        }
                        for fact in item.get("facts", [])
                    ],
                }
                for item in story_layer.get("cards", [])
            ],
            "instructions": (
                "Проведи строгую независимую редакторскую проверку КАЖДОЙ позиции, не пропускай "
                "сомнительные утверждения только потому, что они звучат правдоподобно. Сопоставь "
                "вопрос, роль позиции, verified_meaning, verified_keywords и трактовку. Вопрос "
                "задаёт тему, но НЕ подтверждает биографические факты, поступки, причины или "
                "события. Для каждого замечания приведи точную цитату из трактовки "
                "и дословную опору из verified_meaning, verified_keywords, response_contract "
                "или position_focus. В excerpt цитируй минимальную неподтверждённую часть, "
                "а не всё предложение, если большая его часть прямо следует из значения карты. "
                "confidence=high — прямое противоречие, конкретный выдуманный факт или уверенное "
                "обещание; confidence=medium — неподтверждённое развитие смысла, лишняя причина, "
                "предполагаемый мотив или конкретизация, которая не следует из карты. "
                "Не нужно объявлять ошибкой осторожную символическую интерпретацию, которая "
                "действительно следует из значения карты. "
                "Не считай допустимую символическую конкретизацию ошибкой только потому, "
                "что она не повторяет слова meaning дословно. Расширение допустимо, если оно "
                "сохраняет центральный смысл и не выдаёт предположение за установленный факт. "
                "Перевёрнутая карта сама по себе не означает негатив: "
                "в позиции «Что порадует?» найди конкретную пользу/облегчение/удовлетворение, "
                "а не просто перечисление усталости, страха или сомнений. В позиции «Что "
                "огорчит?» не выдумывай негатив у поддерживающей карты. Не требуй буквального "
                "повтора названия позиции; допускай нюанс и конструктивную переоценку. "
                "Если текст говорит, что радость/польза — это возможность принять усталость, "
                "снизить давление, отдохнуть или восстановить силы, считай это валидной "
                "положительной стороной, а не утверждением, будто сама усталость приятна. "
                "Не отвергай такую трактовку только из-за упоминания негативного состояния. "
                "В позиции «Что порадует?» для карты выбора и равновесия допустимая польза — "
                "спокойствие, пауза и возможность взвесить варианты без спешки; не требуй, "
                "чтобы карта обещала лёгкое решение. В позиции «Что огорчит?» давление, "
                "потеря контроля или конфликт могут прямо соответствовать роли; в позиции "
                "«Что начнётся?» начало дисбаланса или спешки тоже может отвечать роли. "
                "Не отмечай смысловое совпадение как mismatch только потому, что значение "
                "карты неприятное или предупреждающее. "
                "Отдельно проверяй: 1) не превращает ли трактовка символ карты в утверждение, "
                "что пользователь действительно что-то сделал или пережил; 2) не добавляет ли "
                "причину/последствие, которых нет в значении; 3) не обещает ли будущее; 4) не "
                "подменяет ли предмет вопроса общим советом; 5) не искажает ли ориентацию и "
                "центральное значение. Примеры замечаний: «что создало напряжение в подготовке» "
                "— неподтверждённое последствие; «ключ к успеху лежит в тишине» — выдуманная "
                "причинная формула; «вас ждёт прорыв» — обещание результата. Маркеры «может», "
                "«вероятно» и «возможно» сами по себе не оправдывают выдуманные детали. "
                "В позиции «Прошлое» не принимай утверждения в прошедшем времени о том, что "
                "пользователь или его проект точно пережил, сделал или развивал, за факт: если "
                "этого нет во входных данных, трактовка должна говорить о возможном контексте "
                "карты, а не о подтверждённой биографии. Для позиции «Что мешает» допустимо "
                "прямо сказать «явного препятствия не видно», если карта поддерживающая; не "
                "добавляй к этому причинное объяснение или обещание успеха. Для позиции «Что "
                "помогает» допустим конструктивный шаг, прямо вытекающий из риска карты, но не "
                "выдавай его за уже имеющееся качество человека. В позициях «Итог», «Результат» "
                "и «Перспектива» описывай вероятный результат, не заменяй его повелительным "
                "советом («выстройте», «возьмите руководство»). Для описательных месячных "
                "позиций также не подменяй состояние месяца инструкцией к действию. "
                "Causal overreach отмечай, когда причина или следствие не подтверждены входными "
                "данными; не путай это с кратким объяснением, которое прямо содержится в meaning. "
                "Не помечай как unsupported требование или нюанс, если он прямо следует из "
                "meaning: например, «важно успевать за темпом» и «требует умения успевать за "
                "темпом» — один и тот же смысл; «события ускоряются» и «события ускорятся» "
                "тоже равнозначны. Это не новая причинная связь. Не выдавай "
                "обычную переформулировку проверенного значения за выдуманное следствие. "
                "Также не считай «работа/процесс мог превращаться в рутину» ошибкой, если "
                "verified_meaning прямо говорит, что работа превращается в рутину: описание "
                "возможного прошлого контекста не утверждает, что он доказанно вызвал настоящее. "
                "Если verified_meaning прямо упоминает быстрые решения, их осторожное упоминание "
                "как одного из возможных проявлений ускорения не является выдумкой; отмечай "
                "только если трактовка превращает вариант в обязательное событие. "
                "Если verified_meaning перечисляет два признака через «и», точку с запятой или "
                "запятую, считай их параллельными проявлениями, а не причинной цепочкой. "
                "Не отмечай как ошибку простое повторение обоих признаков; отмечай только если "
                "трактовка добавляет причинный союз или новую причину, которой нет в значении. "
                "Учитывай смысловую эквивалентность, а не только одинаковые глаголы: если meaning "
                "говорит «человек не замечает то, что ему предлагают», фраза «усталость мешает "
                "заметить предложения» передаёт ту же связь и не является новой причинностью. "
                "Если meaning прямо называет холодность, критику или замкнутость защитой от боли, "
                "а роль позиции — «Пересечение» или «Что мешает», допустимо назвать эти проявления "
                "препятствием открытому взаимодействию: это ответ на функцию позиции, а не новый "
                "психологический механизм. Не добавляй только отсутствующие в meaning причины "
                "самой холодности или критики. "
                "Для позиции «Что помогает» с картой, в значении которой нет позитивной опоры, "
                "допустим конструктивный ответ о том, какое действие нейтрализует риск; не считай "
                "ошибкой формулировку «поможет замечать чужое влияние, не подавлять чувства и "
                "принимать решение самостоятельно». Но прямое «вам мешает X» в этой позиции — "
                "несоответствие роли. "
                "Не помечай как ошибку нейтральную формулировку «возможен более быстрый темп, "
                "сопровождаемый новостями и быстрыми решениями», если эти признаки прямо "
                "перечислены в verified_meaning; отмечай только превращение их в обязательное "
                "действие пользователя или причинную цепочку. "
                "Например, если meaning говорит «нетерпение и вспыльчивость; начатое бросается "
                "на полпути», фраза «возможны нетерпение и вспыльчивость, а начатое может "
                "остаться незавершённым» сохраняет два параллельных проявления; «вспыльчивость "
                "приведёт к тому, что начатое бросят» добавляет причинную связь. "
                "Для перевёрнутой Смерти формулировка «если продолжать цепляться за старое, "
                "кризис может затянуться» прямо соответствует verified_meaning («кризис "
                "затягивается, потому что от старого не отказываются») и не является "
                "неподтверждённым условием. Для перевёрнутой Шестёрки Подсвечников значение "
                "«риск зазнайства» не подтверждает отдельный психологический механизм вроде "
                "«самолюбие мешает увидеть реальную картину успеха»; такую причинную трактовку "
                "следует отмечать. "
                "Position mismatch отмечай только если текст не отвечает роли позиции или прямо "
                "ей противоречит; второстепенный совет не делает описание несовместимым. "
                "Если вопрос касается конкретной сферы или изменения во времени, учитывай её при "
                "оценке всех позиций. В месячном раскладе краткий практический нюанс допустим, "
                "но не должен полностью заменять описание темы месяца в заданной сфере. "
                "Wrong card meaning отмечай, только если искажено центральное значение или "
                "выбран смысл, противоречащий verified meaning; не требуй одного-единственного "
                "синонима. Для карточной сюжетной информации учитывай story_evidence: "
                "scene_attribution "
                "показывает только атрибуцию изображения в колоде, а не доказанный факт романа; "
                "конкретный сюжетный факт подтверждён только если он есть в verified_facts. "
                "Не отмечай стиль, длину или отсутствие оптимизма как ошибку. Проверь каждую "
                "позицию отдельно; если конкретная фраза выходит за пределы данных, верни её "
                "как unsupported_claim или causal_overreach с confidence=medium/high, а не "
                "пропускай. Если после проверки нарушения действительно нет, верни пустой список. "
                "Для каждого найденного нарушения обязательно дай suggested_rewrite — ПОЛНЫЙ "
                "исправленный текст всего поля, а не отдельный фрагмент. Для position_* сохрани "
                "короткий тезис **...** и одно или два законченных предложения; "
                "исправь все отмеченные "
                "причины, факты, мотивы и несоответствия, не добавляя новых. Для synthesis и "
                "advice верни полное исправленное поле. Если безопасно исправить нельзя, "
                "верни пустую строку. Не переписывай поле, если нарушений нет."
            ),
        }
        audit_runtime = {
            **runtime,
            "ollama_chat_model": audit_model,
            "temperature": 0.0,
            "max_interpretation_tokens": min(
                int(runtime.get("max_interpretation_tokens", 1200)), 1200
            ),
        }
        auditor = OllamaClient(audit_runtime)
        audit_stage = (
            "initial"
            if audit_attempts == 0
            else "post_repair"
            if audit_attempts == 1
            else "final_check"
        )
        try:
            audit_attempts += 1
            raw_audit = auditor.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Ты независимый редактор таро-трактовок. Ищи только подтверждаемые "
                            "смысловые ошибки, а не различия в стиле или формулировках. "
                            "Сверяй смысл с вопросом, ролью позиции и проверенным значением карты. "
                            "Не подменяй символическую интерпретацию буквальным фактом и не "
                            "объявляй допустимое символическое развитие значения ошибкой. "
                            "Верни JSON строго по схеме."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(audit_input, ensure_ascii=False),
                    },
                ],
                schema=schema,
            )
            parsed = json.loads(raw_audit)
            if not isinstance(parsed.get("issues"), list):
                raise ValueError("Аудитор вернул некорректный список замечаний")
            if runtime.get("capture_audit_trace"):
                audit_trace.append(
                    {
                        "stage": audit_stage,
                        "model": audit_model,
                        "system_prompt": (
                            "Ты независимый редактор таро-трактовок. Ищи только подтверждаемые "
                            "смысловые ошибки, а не различия в стиле или формулировках. "
                            "Сверяй смысл с вопросом, ролью позиции и проверенным значением карты. "
                            "Не подменяй символическую интерпретацию буквальным фактом и не "
                            "объявляй допустимое символическое развитие значения ошибкой. "
                            "Верни JSON строго по схеме."
                        ),
                        "input": audit_input,
                        "response": parsed,
                    }
                )
            grouped: dict[str, list[dict]] = {}
            for issue in parsed["issues"]:
                field = issue.get("field")
                if field not in field_keys:
                    continue
                excerpt = str(issue.get("excerpt", "")).strip()
                basis = str(issue.get("basis", "")).strip()
                field_text = prose_fields(value).get(field, "")
                if not excerpt or excerpt not in field_text:
                    continue
                if issue.get("kind") == "causal_overreach" and field.startswith("position_"):
                    position_id = field.removeprefix("position_")
                    verified_meaning = facts_by_id.get(position_id, {}).get("meaning", "")
                    if _is_supported_parallel_phrase(excerpt, verified_meaning):
                        continue
                source_rows = [
                    item
                    for item in facts["positions"]
                    if field == f"position_{item['position_id']}"
                ]
                source_text = " ".join(
                    source
                    for item in source_rows
                    for source in [
                        item["meaning"],
                        item["position_focus"],
                        item["response_contract"],
                        *item["keywords"],
                    ]
                )
                if issue.get("kind") in {
                    "wrong_card_meaning",
                    "position_mismatch",
                    "orientation_conflict",
                } and (not basis or basis not in source_text):
                    continue
                message = {
                    "confidence": issue.get("confidence", "medium"),
                    "kind": issue.get("kind", "other"),
                    "excerpt": excerpt,
                    "basis": basis,
                    "reason": issue.get("reason", "проверь смысл"),
                    "suggested_rewrite": str(issue.get("suggested_rewrite", "")).strip(),
                }
                grouped.setdefault(field, []).append(message)
            audit_metrics.extend(auditor.call_metrics)
            return grouped
        except Exception as exc:
            audit_metrics.extend(auditor.call_metrics)
            audit_failures.append(f"Независимый смысловой аудит не выполнен: {str(exc)[:180]}")
            if runtime.get("capture_audit_trace"):
                audit_trace.append(
                    {"stage": audit_stage, "model": audit_model, "error": str(exc)[:300]}
                )
            return {}

    position_id_by_key = {
        f"pos_{item['position_n']}": item["position_id"] for item in facts["positions"]
    }
    facts_by_id = {item["position_id"]: item for item in facts["positions"]}

    def merge_deterministic_causal_issues(
        issues: dict[str, list[dict]], value: StructuredReading
    ) -> dict[str, list[dict]]:
        answers = [
            item.model_dump(
                exclude={"position_reason", "ending_target", "core_claim", "position_answer"},
                exclude_defaults=True,
            )
            for item in value.positions
        ]
        for causal_issue in validate_position_causal_claims(answers, facts):
            key = f"position_{causal_issue['position_id']}"
            message = {
                "confidence": "high",
                "kind": "causal_overreach",
                "excerpt": causal_issue["excerpt"],
                "basis": causal_issue["meaning"],
                "reason": causal_issue["reason"],
            }
            existing = issues.setdefault(key, [])
            if not any(item.get("excerpt") == message["excerpt"] for item in existing):
                existing.append(message)
        return issues

    def apply_critic_rewrites(
        issues: dict[str, list[dict]],
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Apply only complete, unambiguous critic rewrites; the final audit remains mandatory."""
        before_fields = prose_fields(reading)
        applied: dict[str, str] = {}
        positions_by_id = {item.position_id: item for item in reading.positions}
        for key, messages in issues.items():
            suggestions = {
                str(item.get("suggested_rewrite", "")).strip()
                for item in messages
                if str(item.get("suggested_rewrite", "")).strip()
            }
            if len(suggestions) != 1:
                continue
            candidate = next(iter(suggestions))
            if candidate == before_fields.get(key, "") or len(candidate) > field_schema_limit(key):
                continue
            if key.startswith("position_"):
                position_id = key.removeprefix("position_")
                if position_id not in positions_by_id:
                    continue
                if not re.match(r"^\*\*[^*]{3,180}\*\*\s+", candidate):
                    continue
                if validate_position_completeness(candidate):
                    continue
                positions_by_id[position_id].interpretation = candidate
            elif key == "synthesis":
                if not candidate.endswith((".", "!", "?", "…")):
                    continue
                reading.synthesis = candidate
            elif key == "advice":
                if not candidate.endswith((".", "!", "?", "…")):
                    continue
                reading.advice = candidate
            else:
                continue
            applied[key] = candidate
        return applied, {key: before_fields[key] for key in applied}

    def reference_validation(value: StructuredReading) -> list[dict]:
        answers_by_key = {
            f"pos_{facts_by_id[item.position_id]['position_n']}": item.interpretation
            for item in value.positions
        }
        reference_facts = {
            "positions": [{"key": key} for key in position_id_by_key],
            "motifs": facts["motifs"],
        }
        return v2_reference.validate_response(
            reference_facts,
            {
                "positions": answers_by_key,
                "synthesis": value.synthesis,
                "advice": value.advice,
            },
            _v2_data(),
            _v2_data()["spec"]["limits"],
            check_number_language=False,
        )

    initial_fields = prose_fields(reading)
    targeted_issues: dict[str, list[str]] = {}
    for issue in reference_validation(reading):
        if issue["severity"] not in {"blocker", "review"}:
            continue
        where = issue["where"]
        key = f"position_{position_id_by_key[where]}" if where in position_id_by_key else where
        targeted_issues.setdefault(key, []).append(
            f"{issue['severity']} / {issue['code']}: {issue['detail']}"
        )
    for key, value in initial_fields.items():
        field_messages = field_issues(value)
        if key.startswith("position_"):
            field_messages.extend(validate_position_completeness(value))
        field_messages.extend(validate_reading_claims(value, selected_cards))
        field_messages.extend(validate_distribution_claims(value, selected_cards))
        if key == "synthesis":
            field_messages.extend(validate_synthesis_claims(value))
        if len(value) >= field_schema_limit(key):
            field_messages.append(
                "Поле достигло технического лимита JSON Schema и могло быть обрезано. "
                "Перепиши его короче, законченными предложениями, сохранив смысл."
            )
        if field_messages:
            targeted_issues.setdefault(key, []).extend(field_messages)
            targeted_issues[key] = list(dict.fromkeys(targeted_issues[key]))
    initial_position_answers = [
        item.model_dump(
            exclude={
                "position_reason",
                "ending_target",
                "core_claim",
                "position_answer",
            },
            exclude_defaults=True,
        )
        for item in reading.positions
    ]
    for alignment_issue in validate_position_alignment(initial_position_answers, facts):
        matching = next(
            (
                item
                for item in facts["positions"]
                if alignment_issue.startswith(f"Позиция «{item['position_title']}»")
            ),
            None,
        )
        if matching:
            key = f"position_{matching['position_id']}"
            targeted_issues.setdefault(key, []).append(alignment_issue)
    for causal_issue in validate_position_causal_claims(initial_position_answers, facts):
        key = f"position_{causal_issue['position_id']}"
        targeted_issues.setdefault(key, []).append(causal_issue["reason"])
    initial_audit_issues = independent_audit(reading)
    for key, audit_messages in initial_audit_issues.items():
        for audit_message in audit_messages:
            targeted_issues.setdefault(key, []).append(
                f"Независимый аудит [{audit_message['kind']}, "
                f"уверенность {audit_message['confidence']}]: "
                f"{audit_message['excerpt']} — {audit_message['reason']} "
                f"(опора: {audit_message['basis']}). "
                "Вариант исправления проверяющего: "
                f"{audit_message.get('suggested_rewrite') or 'не предложен'}"
            )
    for key in list(targeted_issues):
        targeted_issues[key] = list(dict.fromkeys(targeted_issues[key]))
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
                        700 if key.startswith("position_") else 900 if key == "synthesis" else 400
                    ),
                }
                for key in targeted_issues
            },
        }
        repair_user = (
            "Исправь только перечисленные поля, сохранив смысл и литературную манеру "
            "исходной трактовки. "
            "Сохрани все корректные части исходного текста и исправь только отмеченную ошибку. "
            "Не добавляй новые причины, мотивы, обстоятельства или предсказания. Первое "
            "предложение должно отвечать response_contract и сохранять центральное значение "
            "verified_meaning. Для полей position_* сохрани формат **короткий тезис** + ровно "
            "два законченных предложения; удали неподтверждённую причину, мотив или деталь, "
            "не заменяя их новой догадкой. Не сохраняй отмеченную критиком догадку даже в "
            "условной форме: если отмечен выдуманный страх, мотив или мнение окружающих, "
            "удали его полностью и вернись к проверенному значению карты (например, «признание "
            "может не прийти» вместо «вы можете бояться, что окружающие вас не ценят»). "
            "Не соединяй два перечисленных в meaning признака "
            "словами «из-за», «так как», «потому что» или «поэтому», если причина прямо не "
            "указана в meaning; используй нейтральное «и» или «при этом». Если keyword отсутствует "
            "в verified_meaning, не превращай его в факт о пользователе; лучше используй "
            "проверенную формулировку значения. Для карты ускорения используй параллельную "
            "конструкцию «возможен более быстрый темп, сопровождаемый новостями и быстрыми "
            "решениями», а не требование что-то обязательно сделать. Если критик отметил "
            "«требуя быстрых решений», замени на «среди возможных проявлений — быстрые "
            "решения»; не оставляй слова «требует», «нужно», «придётся» или «необходимо» "
            "рядом с перечислением возможных событий. Если отмечено «самолюбие мешает "
            "увидеть реальную картину успеха», замени на прямое значение: «есть риск "
            "зазнайства или показного успеха, а признание может не прийти». Не выдумывай "
            "психологический механизм. У перевёрнутой Смерти допустимо связать цепляние за "
            "старое с затягиванием кризиса, поскольку эта причина прямо указана в meaning. "
            "Для advice достаточно "
            "одного-двух предложений. "
            "Не добавляй фразы ради длины. Сохрани начальный короткий тезис **...**, "
            "если он корректен. "
            "Если значение содержит несколько признаков через двоеточие или точку с запятой, "
            "сохрани их как параллельные темы, не связывай словами «поэтому», «так как», "
            "«из-за этого». Для перевёрнутой Четвёрки Перьев не утверждай, что возвращение "
            "к рутинным задачам вызывает выгорание или неэффективность: значение говорит о "
            "завершении паузы/возвращении к делам либо о том, что отдых не восстанавливает силы. "
            "Передай эти варианты отдельно. Если значение говорит «человек не замечает "
            "предложения», можно сказать, что апатия мешает их заметить — это тот же смысл. "
            "В позиции «Пересечение» холодность, критика или замкнутость, прямо названные "
            "защитой от боли, можно назвать препятствием открытому обмену, не придумывая "
            "дополнительный мотив. "
            "Для позиции «Что помогает», если карта не даёт позитивного ресурса, не называй "
            "негативные признаки помощью и не пиши «вам мешает X»; сформулируй конструктивный "
            "шаг для нейтрализации риска, например: «Поможет замечать чужое влияние, не "
            "подавлять чувства и принимать решение самостоятельно». "
            "Не меняй структуру, "
            "позиции и карты. Не добавляй имена, литературные факты или числовые выводы. "
            "Если данных недостаточно, используй нейтральную формулировку. "
            "Соблюдай лимиты полей из схемы и возвращай только запрошенные ключи.\n"
            "Замечания:\n"
            + json.dumps(targeted_issues, ensure_ascii=False)
            + "\nТекущие значения этих полей:\n"
            + json.dumps({key: initial_fields[key] for key in targeted_issues}, ensure_ascii=False)
            + "\nИсходные данные интерпретации:\n"
            + json.dumps(writer_facts, ensure_ascii=False, separators=(",", ":"))
        )
        if "synthesis" in targeted_issues:
            repair_user += (
                "\nОсобое правило для synthesis: это короткое сопоставление двух-трёх тем, "
                "а не рассказ о развитии событий. Убери причинность, последовательность, "
                "обещания результата и формулировки «путь от… к…», «переход к…», "
                "«позволит», «поможет», «чтобы получить», «ключ к успеху». "
                "Не связывай одну позицию с другой как причину или следствие. "
                "Используй нейтральную конструкцию: «В раскладе соседствуют темы X и Y. "
                "Отдельно заметна тема Z»."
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
            if runtime.get("capture_audit_trace"):
                repair_trace.append(
                    {
                        "issues": targeted_issues,
                        "before": {key: initial_fields[key] for key in targeted_issues},
                        "after": repaired,
                        "system_prompt": system,
                        "user_prompt": repair_user,
                    }
                )
        except Exception as exc:
            repair_flags.append(f"Точечное исправление не удалось: {str(exc)[:180]}")

    post_repair_audit_issues: dict[str, list[dict]] = {}
    if targeted_issues and not repair_flags:
        post_repair_audit_issues = merge_deterministic_causal_issues(
            independent_audit(reading), reading
        )

    # Prefer the critic's complete, independently grounded rewrite when the writer
    # failed to fix a field. Every applied rewrite is checked again by the critic.
    if post_repair_audit_issues and not repair_flags:
        critic_rewrites, critic_before = apply_critic_rewrites(post_repair_audit_issues)
        if critic_rewrites and runtime.get("capture_audit_trace"):
            repair_trace.append(
                {
                    "stage": "critic_suggested_rewrite",
                    "issues": post_repair_audit_issues,
                    "before": critic_before,
                    "after": critic_rewrites,
                }
            )
        remaining_issues = {
            key: messages
            for key, messages in post_repair_audit_issues.items()
            if key not in critic_rewrites
        }
        followup_issues = {
            key: [
                f"Независимый аудит [{item['kind']}, уверенность {item['confidence']}]: "
                f"{item['excerpt']} — {item['reason']} (опора: {item['basis']}). "
                f"Предложенный вариант: {item.get('suggested_rewrite') or 'не предложен'}"
                for item in messages
            ]
            for key, messages in remaining_issues.items()
        }
        if followup_issues:
            followup_schema = {
                "type": "object",
                "additionalProperties": False,
                "required": list(followup_issues),
                "properties": {
                    key: {
                        "type": "string",
                        "maxLength": (
                            700
                            if key.startswith("position_")
                            else 900
                            if key == "synthesis"
                            else 400
                        ),
                    }
                    for key in followup_issues
                },
            }
            followup_before = {key: prose_fields(reading)[key] for key in followup_issues}
            followup_user = (
                "Повторно исправь только перечисленные поля: предыдущая версия всё ещё содержит "
                "замечания независимого проверяющего. Удали отмеченные неподтверждённые причины, "
                "мотивы, психологические состояния и причинные связи полностью; не сохраняй их "
                "даже как предположение. Для позиции «Прошлое» не связывай прошлый контекст с "
                "настоящим словами «привело к», «из-за этого» и подобными. Если значение карты "
                "перечисляет параллельные признаки, не соединяй их через «когда» или «поэтому»: "
                "используй «и», «при этом» или отдельные возможности. Для position_* сохрани "
                "формат **короткий тезис** + одно или два законченных предложения. "
                "Сохрани центральное "
                "значение карты и ответ на роль позиции; не добавляй новых деталей. Верни только "
                "JSON по схеме.\nЗамечания:\n"
                + json.dumps(followup_issues, ensure_ascii=False)
                + "\nТекущие поля:\n"
                + json.dumps(followup_before, ensure_ascii=False)
                + "\nИсходные проверенные данные:\n"
                + json.dumps(writer_facts, ensure_ascii=False, separators=(",", ":"))
            )
            try:
                calls += 1
                followup_raw = client.chat(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": followup_user},
                    ],
                    schema=followup_schema,
                )
                raw_model_responses.append(followup_raw)
                followup_repaired = json.loads(followup_raw)
                if set(followup_repaired) != set(followup_issues) or not all(
                    isinstance(value, str) and value.strip()
                    for value in followup_repaired.values()
                ):
                    raise ValueError("Повторный repair вернул неполный набор полей")
                positions_by_id = {item.position_id: item for item in reading.positions}
                for key, value in followup_repaired.items():
                    if key.startswith("position_"):
                        position_id = key.removeprefix("position_")
                        positions_by_id[position_id].interpretation = value.strip()
                    elif key == "synthesis":
                        reading.synthesis = value.strip()
                    elif key == "advice":
                        reading.advice = value.strip()
                if runtime.get("capture_audit_trace"):
                    repair_trace.append(
                        {
                            "stage": "follow_up",
                            "issues": followup_issues,
                            "before": followup_before,
                            "after": followup_repaired,
                            "system_prompt": system,
                            "user_prompt": followup_user,
                        }
                    )
            except Exception as exc:
                repair_flags.append(f"Повторное точечное исправление не удалось: {str(exc)[:180]}")
        if not repair_flags:
            post_repair_audit_issues = merge_deterministic_causal_issues(
                independent_audit(reading), reading
            )

    prose_safety_flags = sanitize_reading_prose(reading)
    final_fields = prose_fields(reading)
    flag_details: list[dict] = []

    def add_flag(severity: str, code: str, where: str, detail: str, message: str) -> None:
        flag_details.append(
            {
                "severity": severity,
                "code": code,
                "where": where,
                "detail": detail,
                "message": message,
            }
        )

    for validation_issue in reference_validation(reading):
        code = validation_issue["code"]
        where = validation_issue["where"]
        detail = validation_issue.get("detail", "")
        if code == "unsupported_name":
            message = f"В авторском тексте упомянуто неподтверждённое имя: {detail}."
        elif code == "too_long":
            message = f"Поле {where} превышает лимит из rules_spec.json: {detail}."
        elif code == "empty_field":
            message = f"Поле {where} пустое."
        elif code == "plot_language":
            message = f"В поле {where} есть сюжетная лексика, проверьте формулировку: {detail}."
        elif code == "number_language":
            message = f"В поле {where} есть числовое утверждение без основания в фоне: {detail}."
        else:
            message = f"Проверка структуры ({where}): {code} {detail}".strip()
        add_flag(validation_issue["severity"], code, where, detail, message)

    for key, value in final_fields.items():
        if key.startswith("position_"):
            if value.strip() == "Интерпретация позиции требует уточнения.":
                detail = (
                    "Модель не смогла дать законченную трактовку позиции даже после repair; "
                    "нужна ручная переработка."
                )
                add_flag("blocker", "incomplete_interpretation", key, detail, detail)
            for completeness_issue in validate_position_completeness(value):
                add_flag(
                    "blocker",
                    "incomplete_interpretation",
                    key,
                    completeness_issue,
                    completeness_issue,
                )
        for story_issue in validate_story_draft(value, story_layer):
            add_flag("blocker", "unsupported_story_name", key, story_issue, story_issue)
        claim_flags = validate_reading_claims(value, selected_cards)
        claim_flags.extend(validate_distribution_claims(value, selected_cards))
        for claim_issue in claim_flags:
            add_flag("review", "card_distribution_claim", key, claim_issue, claim_issue)
    for synthesis_issue in validate_synthesis_claims(reading.synthesis):
        add_flag("blocker", "synthesis_causality", "synthesis", synthesis_issue, synthesis_issue)
    for repair_issue in repair_flags:
        # A failed repair means at least one blocker/review finding from the
        # initial validation remains unresolved. Do not silently downgrade it
        # to a manual-review note that the send path may overlook.
        add_flag("blocker", "repair_issue", "root", repair_issue, repair_issue)
    for audit_failure in audit_failures:
        add_flag("blocker", "independent_audit_unavailable", "root", audit_failure, audit_failure)
    for key, audit_messages in post_repair_audit_issues.items():
        for audit_issue in audit_messages:
            audit_issue_text = (
                f"Независимый аудит [{audit_issue['kind']}]: {audit_issue['excerpt']} — "
                f"{audit_issue['reason']} (опора: {audit_issue['basis']})"
            )
            severity = "blocker" if audit_issue["confidence"] == "high" else "review"
            code = (
                "independent_audit_unresolved"
                if severity == "blocker"
                else "independent_audit_review"
            )
            add_flag(severity, code, key, audit_issue_text, audit_issue_text)
    for safety_issue in prose_safety_flags:
        severity = (
            "blocker"
            if "Интерпретация позиции требует уточнения" in safety_issue
            else "review"
        )
        add_flag(severity, "prose_sanitized", "root", safety_issue, safety_issue)
    position_answers = [
        item.model_dump(
            exclude={
                "position_reason",
                "ending_target",
                "core_claim",
                "position_answer",
            },
            exclude_defaults=True,
        )
        for item in reading.positions
    ]
    for alignment_issue in validate_position_alignment(position_answers, facts):
        severity = "blocker" if "описывает только трудность" in alignment_issue else "review"
        add_flag(severity, "position_alignment", "positions", alignment_issue, alignment_issue)
    for causal_issue in validate_position_causal_claims(position_answers, facts):
        add_flag(
            "blocker",
            "position_causality",
            f"position_{causal_issue['position_id']}",
            causal_issue["excerpt"],
            causal_issue["reason"],
        )
    for story_layer_issue in validate_story_layer(story_layer, selected_cards):
        if (
            "пока нет отдельного проверенного факта" in story_layer_issue
            or "нет ссылки на источник" in story_layer_issue
        ):
            severity = "info"
            code = "story_evidence_missing"
        elif any(
            token in story_layer_issue
            for token in ("не совпадает", "ошибочно", "отсутствует корректный")
        ):
            severity = "blocker"
            code = "story_evidence_invalid"
        else:
            severity = "review"
            code = "story_evidence_review"
        add_flag(severity, code, "story_layer", story_layer_issue, story_layer_issue)
    text, telegram_html = render_reading(
        reading,
        facts,
        user_name=str(payload.get("first_name") or ""),
        signature=str(runtime.get("signature") or ""),
    )
    story_report = render_story_report(story_layer)
    if len(text) > max_chars:
        message = f"Текст длиннее мягкого общего ориентира: {len(text)} / {max_chars} символов."
        add_flag("info", "soft_total_length", "rendered_text", str(len(text)), message)
    unique_flags = []
    seen_flags = set()
    for flag in flag_details:
        signature = (flag["severity"], flag["code"], flag["where"], flag["detail"])
        if signature not in seen_flags:
            seen_flags.add(signature)
            unique_flags.append(flag)
    model_metrics = client.call_metrics
    all_model_metrics = model_metrics + audit_metrics
    return {
        "text": text,
        "telegram_html": telegram_html,
        "story_report": story_report,
        "model": runtime.get("ollama_chat_model", get_settings().ollama_chat_model),
        "structured": reading.model_dump(
            exclude={
                "uncertainties": True,
                "synthesis_positions": True,
                "positions": {
                    "__all__": {
                        "position_reason",
                        "ending_target",
                        "core_claim",
                        "position_answer",
                    }
                },
            },
            exclude_defaults=True,
        ),
        "facts": facts,
        "flags": list(dict.fromkeys(flag["message"] for flag in unique_flags)),
        "flag_details": unique_flags,
        "calls": len(raw_model_responses) + audit_attempts,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "model_metrics": {
            "calls": len(model_metrics) + len(audit_metrics),
            "prompt_tokens": sum(item["prompt_eval_count"] for item in all_model_metrics),
            "output_tokens": sum(item["eval_count"] for item in all_model_metrics),
            "model_duration_ms": round(
                sum(item["total_duration_ms"] for item in all_model_metrics), 2
            ),
            "call_details": all_model_metrics,
        },
        "retrieval": "not_used_card_ids_are_known",
        "raw_model_responses": raw_model_responses,
        **(
            {
                "writer_trace": writer_trace,
                "audit_trace": audit_trace,
                "repair_trace": repair_trace,
            }
            if runtime.get("capture_audit_trace")
            else {}
        ),
    }
