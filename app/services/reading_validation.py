"""Deterministic checks for factual claims about the drawn cards and deck rules."""

import re
from collections import Counter
from pathlib import Path

from app.services.reading_facts_reference import load_data

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SYNTHESIS_CAUSAL_LINK_PATTERN = re.compile(
    r"(?:привед[её]т\s+к|прив[её]ло\s+к|вед[её]т\s+(?:не\s+)?к|из-за\s+"
    r"(?:этого|[а-яё]+)|благодаря\s+[а-яё]+|потому\s+что|подталкива\w*\s+к|"
    r"поэтому|вследствие\s+этого|в\s+результате\s+этого|что\s+(?:привед[её]т|вызывает|порождает)|"
    r"это\s+(?:вызовет|порождает|обусловит)|следствием\s+станет|за\s+сч[её]т\s+этого|"
    r"усилива\w*|ослабля\w*|меша\w*|блокиру\w*|препятству\w*|"
    r"влияет\s+на|трансформиру\w*\s+в|может\s+прийти\s+через|"
    r"служит\s+(?:основой|фундаментом|опорой)|"
    r"созда[её]т\s+(?:барьер|почву|фундамент|основу|возможность)|"
    r"закладыва\w*\s+(?:основу|фундамент)|перекрыва\w*\s+(?:возможность|путь)|"
    r"если[^.!?]{0,100}(?:сработает|путь\s+будет|результат\s+будет|исход\s+будет|"
    r"получится|привед[её]т|станет\s+возможным)|"
    r"это\s+вед[её]т\s+к|это\s+созда[её]т\s+(?:напряжение|риск)|"
    r"созда[её]т\s+(?:напряжение|риск)|становится\s+причиной|следовательно|"
    r"(?:успех|результат|исход|развитие|решение|итог)\s+зависит\s+от|"
    r"(?:устойчивость|успех|результат|исход|гармония)\s+прид[её]т\s+через|"
    r"(?:стабильность|устойчивость|гармония|успех|результат)\s+(?:через|посредством)\s+[а-яё]+|"
    r"(?:стабильность|устойчивость|гармония|успех|результат)\s+"
    r"(?:достигается|обеспечивается|формируется)\s+через|"
    r"(?:путь|переход|движение|развитие|динамика)\s+от\s+[^.!?]{1,140}\s+"
    r"(?:через\s+[^.!?]{1,80}\s+)?к\s+|путь\s+от\s+[^.!?]{1,120}\s+к\s+|"
    r"переход\w*\s+к\s+|может\s+стать\s+шагом\s+к\s+|"
    r"\bот\s+[^.!?]{1,120}\s+к\s+|путь\w*\s+к\s+[^.!?]{0,80}\s+через\s+|"
    r"открыва\w*\s+путь\s+к\s+|ключев\w*\s+ресурс\w*\s+для\s+(?:выхода|достижения|получения)|"
    r"(?:обретени\w*|достижени\w*|получени\w*)[^.!?]{0,100}\s+через\s+|"
    r"за\s+котор\w*\s+следу\w*|после\s+чего|в\s+итоге|затем|последовательно|"
    r"акцент\s+смеща\w*\s+на|возвращени\w*\s+к\s+|"
    r"формиру\w*\s+атмосфер\w*\s*,?\s*когда\s+|"
    r"выход\w*\s+(?:из\s+[^.!?]{0,80}\s+)?лежит\s+через|"
    r"ключ\w*\s+к\s+(?:успеху|результату|решению)|"
    r"чтобы\s+(?:в\s+итоге\s+)?(?:получить|добиться|построить|достичь|обеспечить)|"
    r"поможет\s+(?:вам\s+)?(?:получить|создать|построить|достичь|перейти|рассеять|сформировать)|"
    r"зависит\s+от\s+(?:вашей|твоей)\s+способности|(?:только|лишь)\s+при\s+[а-яё]+|"
    r"создал[аои]?\s+(?:основу|условия|напряжение|почву)|"
    r"созда[еёю]т\s+(?:основу|условия|напряжение|почву)|"
    r"что\s+(?:раскроет|позволит|создаст|обеспечит|даст|усилит|ослабит)|"
    r"это\s+позволит|что\s+позволяет|позволя\w*|при\s+условии|"
    r"(?:усилия|действия|шаги|решение)\s+(?:дадут|принесут|обеспечат|позволят)|"
    r"(?:прошлое|опыт|уединение|поддержка)\s+(?:дало|дали|помогло|позволило)|"
    r"требует\s+(?:смены|преодоления|принятия|готовности|умения|способности|"
    r"отпускания|отказа|пересмотра|терпения))",
    re.IGNORECASE,
)


def validate_synthesis_claims(text: str) -> list[str]:
    """Flag explicit causal links in synthesis for human review/targeted repair."""
    if SYNTHESIS_CAUSAL_LINK_PATTERN.search(text):
        return [
            "Синтез связывает позиции причинно-следственной связью; оставьте сопоставление "
            "тем или контрастов, если причинность прямо не задана значениями карт."
        ]
    return []


POSITION_CAUSAL_CONNECTOR_PATTERN = re.compile(
    r"из-за|потому\s+что|так\s+как|вследствие|привед[её]т\s+к|прив[её]л[аои]?\s+к|"
    r"приводит\s+к|поэтому|(?:,\s*что\s+(?:привело|создало|вызвало))|"
    r"в\s+результате|меша\w*|если\s+вы\s+(?:продолжите|будете)\s+",
    re.IGNORECASE,
)
SOURCE_CAUSAL_MEANING_PATTERN = re.compile(
    r"потому\s+что|поскольку|из-за|меша\w*|привод\w*\s+к|"
    r"становится\s+причиной|вследствие|не\s+замеча\w*",
    re.IGNORECASE,
)


def validate_position_causal_claims(positions: list[dict], facts: dict) -> list[dict]:
    """Reject causal links that the selected card meaning does not itself establish."""
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    issues: list[dict] = []
    for answer in positions:
        fact = fact_by_id[answer["position_id"]]
        prose = answer.get("interpretation", "")
        meaning = fact.get("meaning", "")
        match = POSITION_CAUSAL_CONNECTOR_PATTERN.search(prose)
        if not match:
            continue
        # A causal relation is allowed only when the card's verified meaning
        # explicitly expresses one and the text uses a matching source concept.
        supported = False
        if SOURCE_CAUSAL_MEANING_PATTERN.search(meaning):
            context = prose[max(0, match.start() - 70) : min(len(prose), match.end() + 90)]
            meaning_terms = {
                item[:6] for item in re.findall(r"[а-яё]{6,}", meaning.casefold())
            }
            context_terms = {
                item[:6] for item in re.findall(r"[а-яё]{6,}", context.casefold())
            }
            supported = len(meaning_terms & context_terms) >= 1
        if supported:
            continue
        issues.append(
            {
                "position_id": answer["position_id"],
                "position_title": fact["position_title"],
                "excerpt": prose[max(0, match.start() - 55) : min(len(prose), match.end() + 70)],
                "meaning": meaning,
                "reason": (
                    f"Позиция «{fact['position_title']}»: трактовка строит причинную или "
                    "временную связь, которой нет в проверенном значении карты. Сохраните "
                    "перечисленные признаки как параллельные темы."
                ),
            }
        )
    return issues


SAME_NUMBER_PATTERN = re.compile(
    r"(?:одинаков\w*\s+(?:номер\w*|числ\w*)|один\s+и\s+тот\s+же\s+номер\w*|"
    r"номер\w*\s+(?:совпада\w*|одинаков\w*))",
    re.IGNORECASE,
)
REPEATED_NUMBER_PATTERN = re.compile(
    r"(?:повторяющ\w*\s+(?:номер\w*|числ\w*)|повтор\w*\s+номер\w*|"
    r"несколько\s+(?:карт\s+)?с\s+одним\s+номером)",
    re.IGNORECASE,
)
NUMBER_SEQUENCE_PATTERN = re.compile(
    r"(?:числов\w*\s+последовательност\w*|последовательност\w*\s+(?:чисел|номеров))",
    re.IGNORECASE,
)
NUMBER_PREVALENCE_PATTERN = re.compile(
    r"(?:преобладани\w*\s+(?:числа\s*)?(?P<digit>\d+|туз\w*|двойк\w*|тройк\w*|"
    r"четверк\w*|пятерк\w*|шестер\w*|семерк\w*|восьмерк\w*|девятк\w*|десят\w*)|"
    r"(?:число|номер)\s+(?P<digit2>\d+)\s+(?:преоблада\w*|доминиру\w*))",
    re.IGNORECASE,
)
NUMBER_REPEATED_COUNT_PATTERN = re.compile(
    r"(?:число|номер)\s*(?P<digit>\d+|туз\w*|двойк\w*|тройк\w*|"
    r"четверк\w*|пятерк\w*|шестер\w*|семерк\w*|восьмерк\w*|девятк\w*|десят\w*)"
    r"\s+(?:встреча\w*|появля\w*|повторя\w*)\s+"
    r"(?:дважды|двукратн\w*|два\s+раза|2\s+раза|трижды|трёхкратн\w*|"
    r"три\s+раза|3\s+раза|\d+\s+раза?)",
    re.IGNORECASE,
)
NUMBER_SPECIFIC_REPEAT_PATTERN = re.compile(
    r"(?:число|номер)\s*(?P<digit>\d+|три|туз\w*|двойк\w*|тройк\w*|"
    r"четверк\w*|пятерк\w*|шестер\w*|семерк\w*|восьмерк\w*|девятк\w*|десят\w*)"
    r"\s+(?:повторя\w*|встреча\w*\s+повторно)",
    re.IGNORECASE,
)
NUMBER_RANK_REPEAT_PATTERN = re.compile(
    r"повторяющ\w*\s+(?P<digit>двойк\w*|тройк\w*|четверк\w*|пятерк\w*|"
    r"шестер\w*|семерк\w*|восьмерк\w*|девятк\w*|десят\w*)",
    re.IGNORECASE,
)
NUMBER_DUPLICATION_PATTERN = re.compile(
    r"дублир\w*\s+(?:числа|номера)\s*[«“\"]?"
    r"(?P<digit>\d+|три|туз\w*|двойк\w*|тройк\w*|четверк\w*|пятерк\w*|"
    r"шестер\w*|семерк\w*|восьмерк\w*|девятк\w*|десят\w*)",
    re.IGNORECASE,
)
NUMBER_DUPLICATION_CLAUSE_PATTERN = re.compile(r"дублир\w*[^.!?]{0,120}", re.IGNORECASE)
NUMBER_LABEL_PATTERN = re.compile(
    r"(?:числа|номера)\s*[«“\"]?"
    r"(?P<digit>\d+|три|туз\w*|двойк\w*|тройк\w*|четверк\w*|пятерк\w*|"
    r"шестер\w*|семерк\w*|восьмерк\w*|девятк\w*|десят\w*)",
    re.IGNORECASE,
)
NUMBER_PAIR_MOTIF_PATTERN = re.compile(
    r"(?:две|два|2)\s+(?P<digit>двойк\w*|тройк\w*|четверк\w*|пятерк\w*|"
    r"шестер\w*|семерк\w*|восьмерк\w*|девятк\w*|десят\w*)"
    r"(?:\s*\([^)]{0,100}\))?[^.!?]{0,100}"
    r"(?:мотив\w*|повтор\w*|преобладани\w*|доминиру\w*|усилива\w*)",
    re.IGNORECASE,
)
NUMBER_CARD_COUNT_PATTERN = re.compile(
    r"(?P<count>одна|один|две|два|три|четыре|пять|шесть|семь|восемь|девять|десять|\d+)"
    r"\s+(?:числовые\s+)?карты?\s+с\s+(?:числом|номером)\s*[«“\"]?"
    r"(?P<digit>\d+|три|туз\w*|двойк\w*|тройк\w*|четверк\w*|пятерк\w*|"
    r"шестер\w*|семерк\w*|восьмерк\w*|девятк\w*|десят\w*)[»”\"]?",
    re.IGNORECASE,
)
NUMBER_WORDS = {
    "туз": 1,
    "три": 3,
    "двойк": 2,
    "тройк": 3,
    "четверк": 4,
    "пятерк": 5,
    "шестер": 6,
    "семерк": 7,
    "восьмерк": 8,
    "девятк": 9,
    "десят": 10,
}
COUNT_WORDS = {
    "одна": 1,
    "один": 1,
    "две": 2,
    "два": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
}


def _parse_number(claimed: str) -> int | None:
    try:
        return int(claimed)
    except ValueError:
        normalized = claimed.casefold().replace("ё", "е")
        return next(
            (value for word, value in NUMBER_WORDS.items() if normalized.startswith(word)),
            None,
        )


def validate_reading_claims(text: str, selected_cards: list[dict]) -> list[str]:
    """Check numeric-pattern claims against actual card numbers and dataset rules.

    The deck's rule_numbers only assigns a stronger repeated-number motif when
    at least three drawn pip cards share the same number. It defines no special
    symbolism for a descending or ascending sequence of different numbers.
    """
    minimum_rank_count = load_data(DATA_DIR)["spec"]["number_motif"]["min_count"]
    numeric_cards = [
        card
        for card in selected_cards
        if card.get("arcana") == "minor" and card.get("number") is not None
    ]
    numbers = [int(card["number"]) for card in numeric_cards]
    counts = Counter(numbers)
    flags: list[str] = []

    if SAME_NUMBER_PATTERN.search(text) and len(set(numbers)) > 1:
        flags.append(
            "Числовое утверждение неверно: в выпавших числовых картах номера "
            f"различаются ({', '.join(map(str, numbers))}); нельзя говорить, что они одинаковые."
        )

    if (
        REPEATED_NUMBER_PATTERN.search(text)
        and max(counts.values(), default=0) < minimum_rank_count
    ):
        flags.append(
            "Нельзя заявлять о повторяющемся числовом мотиве: правило датасета "
            f"усиливает его только при {minimum_rank_count} или более картах одного номера."
        )

    if NUMBER_SEQUENCE_PATTERN.search(text) and len(set(numbers)) > 1:
        flags.append(
            "Датасет не задаёт отдельного значения последовательности разных номеров; "
            f"отмечать можно только реально повторившийся номер по правилу {minimum_rank_count}+."
        )

    repeated_count_claims = {
        _parse_number(match.group("digit"))
        for pattern in (
            NUMBER_REPEATED_COUNT_PATTERN,
            NUMBER_PAIR_MOTIF_PATTERN,
            NUMBER_SPECIFIC_REPEAT_PATTERN,
            NUMBER_RANK_REPEAT_PATTERN,
            NUMBER_DUPLICATION_PATTERN,
        )
        for match in pattern.finditer(text)
    }
    for clause in NUMBER_DUPLICATION_CLAUSE_PATTERN.finditer(text):
        repeated_count_claims.update(
            _parse_number(match.group("digit"))
            for match in NUMBER_LABEL_PATTERN.finditer(clause.group())
        )
    for claimed_number in sorted(number for number in repeated_count_claims if number is not None):
        actual_count = counts.get(claimed_number, 0)
        if actual_count < minimum_rank_count:
            flags.append(
                f"Нельзя утверждать, что число {claimed_number} повторяется: "
                f"в раскладе оно встречается {actual_count} раз(а), "
                f"а правило датасета требует не менее {minimum_rank_count} карт одного номера."
            )

    for match in NUMBER_CARD_COUNT_PATTERN.finditer(text):
        count_token = match.group("count").casefold()
        claimed_count = int(count_token) if count_token.isdigit() else COUNT_WORDS[count_token]
        counted_number = _parse_number(match.group("digit"))
        if counted_number is None:
            continue
        actual_count = counts.get(counted_number, 0)
        if claimed_count != actual_count:
            flags.append(
                f"Числовое утверждение неверно: заявлено {claimed_count} карт с числом "
                f"{counted_number}, фактически в раскладе {actual_count}."
            )
        tail = text[match.end() : match.end() + 100]
        if actual_count < minimum_rank_count and re.search(
            r"(?:мотив\w*|повтор\w*|усилива\w*|преобладани\w*|доминиру\w*)",
            tail,
            flags=re.IGNORECASE,
        ):
            flags.append(
                f"Нельзя усиливать мотив числа {counted_number}: "
                f"в раскладе оно встречается {actual_count} раз(а), "
                f"а правило датасета требует не менее {minimum_rank_count} карт одного номера."
            )

    prevalence = NUMBER_PREVALENCE_PATTERN.search(text)
    if prevalence:
        claimed = prevalence.group("digit") or prevalence.group("digit2")
        prevalence_number = _parse_number(claimed)
        if prevalence_number is not None and counts.get(prevalence_number, 0) < minimum_rank_count:
            flags.append(
                f"Нельзя говорить о преобладании числа {prevalence_number}: "
                f"в раскладе оно встречается {counts.get(prevalence_number, 0)} раз(а), "
                f"а правило датасета требует не менее {minimum_rank_count} карт одного номера."
            )

    return list(dict.fromkeys(flags))


MAJOR_COUNT_PATTERN = re.compile(
    r"(?P<count>одиннадцать|двенадцать|тринадцать|четырнадцать|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|\d+)"
    r"\s+(?:старш(?:их|ие)\s+аркан\w*|аркан\w*\s+старш\w*)",
    re.IGNORECASE,
)
COURT_COUNT_PATTERN = re.compile(
    r"(?P<count>одиннадцать|двенадцать|тринадцать|четырнадцать|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|\d+)"
    r"\s+придворн\w*\s+карт\w*",
    re.IGNORECASE,
)
MAJOR_PREVALENCE_PATTERN = re.compile(
    r"(?:преоблада\w*|доминиру\w*|много)\s+старш\w*\s+аркан\w*", re.I
)
MAJOR_PREVALENCE_REVERSE_PATTERN = re.compile(
    r"старш\w*\s+аркан\w*[^.!?]{0,45}(?:преоблада\w*|доминиру\w*|составля\w*\s+большинств\w*)",
    re.I,
)
COURT_PREVALENCE_PATTERN = re.compile(
    r"(?:преоблада\w*|доминиру\w*|много)\s+придворн\w*\s+карт\w*", re.I
)
COURT_PREVALENCE_REVERSE_PATTERN = re.compile(
    r"придворн\w*\s+карт\w*[^.!?]{0,45}(?:преоблада\w*|доминиру\w*|составля\w*\s+большинств\w*)",
    re.I,
)
SUIT_COUNT_PATTERN = re.compile(
    r"(?P<count>одиннадцать|двенадцать|тринадцать|четырнадцать|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|\d+)"
    r"\s+(?:карт\w*\s+(?:масти\s+)?)?(?P<suit>подсвечник\w*|чайных\s+чаш\w*|чаш\w*|пер\w*|монет\w*)",
    re.IGNORECASE,
)
SUIT_PREVALENCE_PATTERN = re.compile(
    r"(?:преоблада\w*|доминиру\w*|большинств\w*|акцент\s+на)"
    r"[^.!?]{0,45}(?P<suit>подсвечник\w*|чайных\s+чаш\w*|чаш\w*|пер\w*|монет\w*)",
    re.IGNORECASE,
)
SUIT_PREVALENCE_REVERSE_PATTERN = re.compile(
    r"(?P<suit>подсвечник\w*|чайных\s+чаш\w*|чаш\w*|пер\w*|монет\w*)"
    r"[^.!?]{0,45}(?:преоблада\w*|доминиру\w*|составля\w*\s+большинств\w*)",
    re.IGNORECASE,
)
SUIT_ALIASES = {
    "candles": ("подсвечник",),
    "teacups": ("чайных чаш", "чаш"),
    "quills": ("пер",),
    "coins": ("монет",),
}


def _parse_count(value: str) -> int | None:
    normalized = value.casefold()
    return int(normalized) if normalized.isdigit() else COUNT_WORDS.get(normalized)


def _resolve_suit(suit_text: str) -> str | None:
    normalized = suit_text.casefold()
    return next(
        (
            key
            for key, aliases in SUIT_ALIASES.items()
            if any(normalized.startswith(alias) for alias in aliases)
        ),
        None,
    )


def _is_positive_prevalence(match: re.Match[str] | None) -> bool:
    return bool(
        match
        and not re.search(
            r"\bне\s+(?:преоблада|доминиру)", match.group(0), re.IGNORECASE
        )
    )


def validate_distribution_claims(text: str, selected_cards: list[dict]) -> list[str]:
    """Validate explicit Major Arcana and court-card counts against the draw."""
    majors = sum(card.get("arcana") == "major" for card in selected_cards)
    courts = sum(
        card.get("arcana") == "minor"
        and card.get("number") is None
        and card.get("rank") is not None
        for card in selected_cards
    )
    suit_counts = Counter(
        card.get("suit")
        for card in selected_cards
        if card.get("arcana") == "minor" and card.get("suit")
    )
    total = len(selected_cards)
    flags: list[str] = []
    for pattern, actual, label in (
        (MAJOR_COUNT_PATTERN, majors, "Старших арканов"),
        (COURT_COUNT_PATTERN, courts, "придворных карт"),
    ):
        for match in pattern.finditer(text):
            claimed = _parse_count(match.group("count"))
            if claimed is not None and claimed != actual:
                flags.append(
                    f"Неверное распределение: заявлено {claimed} {label.lower()}, "
                    f"фактически {actual} из {total}."
                )
    major_prevalence = MAJOR_PREVALENCE_PATTERN.search(text) or (
        MAJOR_PREVALENCE_REVERSE_PATTERN.search(text)
    )
    if _is_positive_prevalence(major_prevalence) and majors < 3:
        flags.append(
            f"Нельзя говорить о преобладании Старших арканов: выпало {majors} из {total}; "
            "правило требует не менее трёх и доли от 40%."
        )
    if (
        _is_positive_prevalence(major_prevalence)
        and total
        and majors / total < 0.4
        and majors >= 3
    ):
        flags.append(
            f"Нельзя говорить о преобладании Старших арканов: их доля {majors}/{total} ниже 40%."
        )
    court_prevalence = COURT_PREVALENCE_PATTERN.search(text) or (
        COURT_PREVALENCE_REVERSE_PATTERN.search(text)
    )
    if _is_positive_prevalence(court_prevalence) and courts < 3:
        flags.append(
            f"Нельзя говорить о преобладании придворных карт: выпало {courts}; "
            "правило требует не менее трёх."
        )
    for match in SUIT_COUNT_PATTERN.finditer(text):
        claimed = _parse_count(match.group("count"))
        suit = _resolve_suit(match.group("suit"))
        if claimed is not None and suit is not None and claimed != suit_counts.get(suit, 0):
            flags.append(
                f"Неверное распределение масти: заявлено {claimed} карт масти {suit}, "
                f"фактически {suit_counts.get(suit, 0)}."
            )
    suit_prevalence_matches = [
        *SUIT_PREVALENCE_PATTERN.finditer(text),
        *SUIT_PREVALENCE_REVERSE_PATTERN.finditer(text),
    ]
    for match in suit_prevalence_matches:
        if not _is_positive_prevalence(match):
            continue
        suit = _resolve_suit(match.group("suit"))
        actual = suit_counts.get(suit, 0) if suit else 0
        minor_count = sum(card.get("arcana") == "minor" for card in selected_cards)
        spec = load_data(DATA_DIR)["spec"]["suit_focus"]
        if suit and (
            actual < spec["min_count"]
            or not minor_count
            or actual / minor_count < spec["min_share"]
        ):
            flags.append(
                f"Нельзя говорить о преобладании масти {suit}: "
                f"{actual} из {minor_count} младших карт; "
                f"правило требует не менее {spec['min_count']} карт и доли {spec['min_share']:.0%}."
            )
    return list(dict.fromkeys(flags))


def validate_position_alignment(positions: list[dict], facts: dict) -> list[str]:
    """Check role-specific semantic signals; model's self-reported fit is not proof."""
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    flags: list[str] = []

    for answer in positions:
        position_id = answer["position_id"]
        fact = fact_by_id[position_id]
        title = fact["position_title"]
        fit = answer["position_fit"]
        prose = answer.get("interpretation", "").casefold()
        focus = f"{title} {fact.get('position_focus', '')}".casefold()
        role_evidence_found = False
        role_issue_added = False

        yes_no_position = bool(
            re.search(r"да\s*/\s*нет|да или нет|итоговый перевес|тон ответа определяется", focus)
        )
        if yes_no_position:
            role_evidence_found = True
            signal = fact.get("yes_no") or "maybe"
            # The dataset stores one card-level yes/no value, not separate
            # upright/reversed values. Do not treat it as a firm polarity reversed.
            if fact.get("orientation") == "reversed":
                signal = "maybe"
            decision_text = prose[:240]
            says_yes = bool(
                re.search(
                    r"скорее\s+да|вероятн\w*\s+да|вероятнее\s+да|"
                    r"(?:ответ|итог)\s*[:—-]?\s*да\b|(?:^|[.!?]\s*)да\b|"
                    r"положительн\w+\s+(?:ответ|перевес)|говорит\s+в\s+пользу\s+да",
                    decision_text,
                )
            )
            says_no = bool(
                re.search(
                    r"скорее\s+нет|вероятн\w*\s+нет|вероятнее\s+нет|"
                    r"(?:ответ|итог)\s*[:—-]?\s*нет\b|(?:^|[.!?]\s*)нет\b|"
                    r"отрицательн\w+\s+(?:ответ|перевес)|говорит\s+не\s+в\s+пользу",
                    decision_text,
                )
            )
            says_conditional = bool(
                re.search(
                    r"зависит\s+от|пока\s+(?:неясно|неопределённо|неопределенно|рано\s+говорить)|"
                    r"нет\s+однозначного\s+ответа|не\s+да[её]т\s+однозначного\s+ответа|"
                    r"однозначно\s+(?:сказать|ответить)\s+нельзя|условн\w+\s+ответ|"
                    r"требует\s+уточнения|решение\s+зависит",
                    decision_text,
                )
            )
            qualified_polarity = bool(
                re.search(
                    r"(?:скорее|вероятн\w*|вероятнее)\s+да|да\s*,?\s*(?:если|при\s+условии)|"
                    r"(?:если|при\s+условии).{0,35}\bда\b",
                    decision_text,
                )
                if says_yes
                else re.search(
                    r"(?:скорее|вероятн\w*|вероятнее)\s+нет|нет\s*,?\s*(?:если|при\s+условии)|"
                    r"(?:если|при\s+условии).{0,35}\bнет\b",
                    decision_text,
                )
                if says_no
                else False
            )
            if not (says_yes or says_no or says_conditional):
                flags.append(
                    f"Позиция «{title}»: не дан ответ «да/нет» или условный вывод; "
                    "начните с «скорее да», «скорее нет», «зависит от условий» или «пока неясно»."
                )
                role_issue_added = True
                role_evidence_found = False
            elif signal in {"likely_yes", "yes"} and says_no:
                flags.append(
                    f"Позиция «{title}»: ответ противоречит сигналу yes_no карты ({signal})."
                )
                role_issue_added = True
                role_evidence_found = False
            elif signal in {"likely_no", "no"} and says_yes:
                flags.append(
                    f"Позиция «{title}»: ответ противоречит сигналу yes_no карты ({signal})."
                )
                role_issue_added = True
                role_evidence_found = False
            elif signal == "maybe" and (says_yes or says_no) and not qualified_polarity:
                flags.append(
                    f"Позиция «{title}»: карта даёт нейтральный сигнал, "
                    "но ответ категоричен; нужен условный или явно вероятностный вывод."
                )
                role_issue_added = True
                role_evidence_found = False

        crossing_position = bool(
            re.search(r"пересеч|что вызывает или усложняет|помощь или помеха", focus)
        )
        obstacle_position = (
            bool(
                re.search(r"препятств|что мешает|помех|что вас разделяет", title.casefold())
                or re.search(r"препятств|что мешает|помех|разделяет|усложняет", focus)
            )
            and not crossing_position
        )
        help_position = (
            bool(
                re.search(r"что помогает|помощь|ресурс|поддержка", title.casefold())
                or re.search(
                    r"что помогает|источник помощи|конкретный ресурс|"
                    r"поддержка как ресурс|какой ресурс поддерживает",
                    focus,
                )
            )
            and not crossing_position
        )
        goal_position = bool(re.search(r"цель|к чему стрем|желаем\w* результат|чего хотите", focus))
        negative_terms = (
            r"меша|препятств|огранич|риск|конфликт|потер|задерж|страх|давлен|нехват|сопротив|"
            r"поверхност|завышенн|неудовлетвор|разочар|сомнительн|неоправдан|несоответ|"
            r"зависим|недостат|неясн|иллюз|обман|перегруз|тревог|уязвим|напряж|"
            r"разноглас|расхожд|закрытост|недовер|дистанц|тупик|нереш|неравн|противореч|"
            r"непризнан|халат|нечест|вражд|искаж|самодовольств|жадност|устал|истощ"
        )
        supportive_terms = (
            r"помога|поддерж|ресурс|опор|возможност|содейств|сильн\w* сторон|способност|"
            r"нейтрализ|замечать\s+чужое\s+влияние|не\s+подавлять\s+чувств|"
            r"самостоятельно\s+принимать\s+решени|не\s+поддава\w*|"
            r"сохранить\s+свою\s+позици|сохранять\s+самостоятельност"
        )
        positive_outcome_position = bool(
            position_id == "what_pleases"
            or re.search(
                r"что порадует|что радует|что принес[её]т радость|благоприятн\w+ сторона",
                title.casefold(),
            )
        )
        if positive_outcome_position:
            benefit_terms = (
                r"облегч|удовлетвор|радост|приятн|порад|наслажден|удобств|выигрыш|"
                r"польз\w*|ценн\w*|восстанов|отдых|свобод|ясност|тепл\w* отнош|"
                r"поддерж|вдохнов|успех|достижен|удобн\w* момент|сниз\w+ нагруз|"
                r"признан\w+ устал|принят\w+ себя|бережн\w+ к себе"
            )
            has_benefit = bool(re.search(benefit_terms, prose))
            has_clear_negative_only = bool(re.search(negative_terms, prose)) and not has_benefit
            if has_clear_negative_only:
                flags.append(
                    f"Позиция «{title}»: трактовка описывает только трудность и не раскрывает, "
                    "что именно может порадовать или принести пользу."
                )
                role_issue_added = True
            elif has_benefit:
                role_evidence_found = True
            elif not re.search(r"неясн|недостаточно данных|карта не да[её]т ответа", prose):
                flags.append(
                    f"Позиция «{title}»: не раскрыта положительная сторона значения карты; "
                    "нужна конкретная польза, облегчение или удовлетворение."
                )
                role_issue_added = True
        goal_terms = (
            r"цель|направлен|ориентир|стрем|желаем|результат|намерен|приоритет|"
            r"баланс|выбор|гибк|сохранить|развивать"
        )
        obstacle_absent = bool(
            re.search(
                r"не\s+(?:видно|просматривается|обнаруживается)\s+(?:явн\w+\s+)?(?:препятств|помех)|"
                r"нет\s+(?:серьёзн\w+|серьезн\w+|значим\w+|явн\w+)?\s*(?:препятств|помех)|"
                r"не\s+(?:видно|просматривается)\s+(?:явн\w+\s+)?(?:конфликт|разноглас|расхожд)|"
                r"(?:явн\w+|значим\w+|серьёзн\w+|серьезн\w+).{0,25}"
                r"(?:конфликт|разноглас|расхожд)\w*\s+нет|"
                r"не\s+является\s+препятствием|не\s+мешает|существенных\s+препятствий\s+нет",
                prose,
            )
        )
        if obstacle_position and not re.search(negative_terms, prose):
            if not obstacle_absent:
                flags.append(
                    f"Позиция «{title}»: не названо конкретное препятствие "
                    "или явно указано его отсутствие."
                )
                role_issue_added = True
            else:
                role_evidence_found = True
        elif obstacle_position:
            role_evidence_found = True
        if help_position and not re.search(supportive_terms, prose):
            flags.append(f"Позиция «{title}»: не назван конкретный ресурс или источник помощи.")
            role_issue_added = True
        elif help_position:
            role_evidence_found = True
        if crossing_position:
            if re.search(negative_terms, prose) or re.search(supportive_terms, prose):
                role_evidence_found = True
            else:
                flags.append(
                    f"Позиция «{title}»: не объяснено, как карта помогает или усложняет ситуацию."
                )
                role_issue_added = True
        if goal_position and not re.search(goal_terms, prose):
            flags.append(
                f"Позиция «{title}»: интерпретация не раскрывает цель или направление позиции."
            )
            role_issue_added = True
        elif goal_position:
            role_evidence_found = True

        advice_position = bool(
            re.search(r"совет|что делать|следующий шаг|каким подходом пользоваться", focus)
        )
        if advice_position:
            advice_terms = (
                r"стоит|нужно|попроб|сдела|возьм|пересмотр|собер|проверь|отлож|сохраня|"
                r"действ|не тороп|проясн|обрат|обсуд|выбер|удел|позаботь|сосредоточ|"
                r"обдум|попрос|начн|продолж|откаж|останов|сниз|огранич|разбер|планир|"
                r"необходимо|рекоменду|предлага|можно|пауза|держать"
            )
            role_evidence_found = bool(re.search(advice_terms, prose)) or role_evidence_found

        # These common spread roles are checked by whether the prose actually
        # addresses the temporal/relational frame, not by the model's fit label.
        contextual_roles = (
            (
                r"прошл|что привело|причин|корн|основани|недавнее прошлое",
                r"прошл|предшеств|предыдущ|раньше|опыт|привел|причин|корн|исток|оставил",
            ),
            (
                r"настоящ|сейчас|текущ|состояние отношений",
                r"настоящ|сейчас|текущ|в данный момент|сегодня|чувству|сталкивает|пережива|находит",
            ),
            (
                r"будущ|перспектив|итог|результат|куда движ|вероятный исход",
                r"будущ|ближайш|перспектив|куда движ|итог|результат|вероятн|вскоре|ожида|"
                r"может возник|может появ|предстоит|возможн",
            ),
            (
                r"вы / ваш подход|ваша роль|ваше отношение|ваша позиция",
                r"ваш подход|ваша роль|ваше отношение|ваша позиция|ваши действия|ваше поведение",
            ),
            (
                r"окружение|люди и обстоятельства|обстоятельства вокруг",
                r"окружение|люди|обстоятельств|вокруг|коллег|близк|со стороны|подталкива|влияет",
            ),
            (
                r"надежды и страхи",
                r"надежд|страх|опасен|тревог|ожидан|брем|боитесь|мечт|ответственност",
            ),
            (
                r"пересеч|что вызывает или усложняет",
                r"усложня|помога|препятств|напряж|вызыва|влияет|помех|сдержива|риск",
            ),
            (
                r"основа|основани|подсозн|корни|скрытые влияния",
                r"в основе|основан|подсозн|скрыт|фундамент|базов|корн|исток",
            ),
        )
        for role_pattern, evidence_pattern in contextual_roles:
            if re.search(role_pattern, focus) and re.search(evidence_pattern, prose):
                # This is only a lexical hint for ordinary alignment, not
                # sufficient evidence to dismiss an explicit model warning.
                break

        # A month is a time slot, not a semantic role requiring a separate
        # lexical marker in every interpretation.
        if re.search(r"\bмесяц\s+\d+\b", title.casefold()):
            role_evidence_found = True

        # A generic lexical overlap with a contextual role is not enough to
        # overrule the model's explicit semantic warning. Role-specific checks
        # above (obstacle/help/advice/month etc.) may still resolve it.
        if fit in {"tension", "unclear"} and not role_evidence_found and not role_issue_added:
            label = "смысловое напряжение" if fit == "tension" else "неопределённость"
            flags.append(f"Позиция «{title}»: модель отметила {label}; требуется ручная проверка.")

        # A supportive upright card in the explicitly negative position is not
        # automatically wrong, but its contextual mechanism must be reviewed.
        if (
            position_id == "what_saddens"
            and fact["orientation"] == "upright"
            and fact.get("tone") == "поддерживающая"
            and fit == "fit"
        ):
            flags.append(
                f"Позиция «{title}»: поддерживающая прямая карта отмечена как прямое соответствие; "
                "проверьте, объяснено ли, что именно создаёт огорчение."
            )

    return list(dict.fromkeys(flags))
