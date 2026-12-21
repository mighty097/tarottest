"""Deterministic checks for factual claims about the drawn cards and deck rules."""

import re
from collections import Counter

SYNTHESIS_CAUSAL_LINK_PATTERN = re.compile(
    r"(?:привед[её]т\s+к|прив[её]ло\s+к|вед[её]т\s+(?:не\s+)?к|из-за\s+"
    r"(?:этого|[а-яё]+)|благодаря\s+[а-яё]+|потому\s+что|подталкива\w*\s+к|"
    r"поэтому|вследствие\s+этого|в\s+результате\s+этого|что\s+(?:привед[её]т|вызывает|порождает)|"
    r"это\s+(?:вызовет|порождает|обусловит)|следствием\s+станет|за\s+сч[её]т\s+этого|"
    r"если[^.!?]{0,100}(?:сработает|путь\s+будет|результат\s+будет|исход\s+будет|"
    r"получится|привед[её]т|станет\s+возможным)|"
    r"это\s+вед[её]т\s+к|это\s+созда[её]т\s+(?:напряжение|риск)|"
    r"созда[её]т\s+(?:напряжение|риск)|становится\s+причиной|следовательно|"
    r"(?:успех|результат|исход|развитие|решение|итог)\s+зависит\s+от|"
    r"(?:устойчивость|успех|результат|исход|гармония)\s+прид[её]т\s+через|"
    r"(?:стабильность|устойчивость|гармония|успех|результат)\s+(?:через|посредством)\s+[а-яё]+|"
    r"(?:стабильность|устойчивость|гармония|успех|результат)\s+"
    r"(?:достигается|обеспечивается|формируется)\s+через|"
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

    if REPEATED_NUMBER_PATTERN.search(text) and max(counts.values(), default=0) < 3:
        flags.append(
            "Нельзя заявлять о повторяющемся числовом мотиве: правило датасета "
            "усиливает его только при трёх или более картах одного номера."
        )

    if NUMBER_SEQUENCE_PATTERN.search(text) and len(set(numbers)) > 1:
        flags.append(
            "Датасет не задаёт отдельного значения последовательности разных номеров; "
            "отмечать можно только реально повторившийся номер по правилу 3+."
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
        if actual_count < 3:
            flags.append(
                f"Нельзя утверждать, что число {claimed_number} повторяется: "
                f"в раскладе оно встречается {actual_count} раз(а), "
                "а правило датасета требует не менее трёх карт одного номера."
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
        if actual_count < 3 and re.search(
            r"(?:мотив\w*|повтор\w*|усилива\w*|преобладани\w*|доминиру\w*)",
            tail,
            flags=re.IGNORECASE,
        ):
            flags.append(
                f"Нельзя усиливать мотив числа {counted_number}: "
                f"в раскладе оно встречается {actual_count} раз(а), "
                "а правило датасета требует не менее трёх карт одного номера."
            )

    prevalence = NUMBER_PREVALENCE_PATTERN.search(text)
    if prevalence:
        claimed = prevalence.group("digit") or prevalence.group("digit2")
        prevalence_number = _parse_number(claimed)
        if prevalence_number is not None and counts.get(prevalence_number, 0) < 3:
            flags.append(
                f"Нельзя говорить о преобладании числа {prevalence_number}: "
                f"в раскладе оно встречается {counts.get(prevalence_number, 0)} раз(а), "
                "а правило датасета требует не менее трёх карт одного номера."
            )

    return list(dict.fromkeys(flags))


def validate_position_alignment(positions: list[dict], facts: dict) -> list[str]:
    """Validate the model's explicit position-fit assessment.

    This is an audit aid, not a semantic judge: a model-declared tension or
    uncertainty is surfaced for human review, while missing/mismatched ending
    targets are mechanically detectable.
    """
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    flags: list[str] = []

    def content_roots(value: str) -> set[str]:
        stop_words = {"или", "что", "это", "для", "при", "после", "перед", "когда"}
        return {
            token[:5]
            for token in re.findall(r"[а-яёa-z0-9]+", value.casefold())
            if len(token) >= 5 and token not in stop_words
        }

    for answer in positions:
        position_id = answer["position_id"]
        fact = fact_by_id[position_id]
        title = fact["position_title"]
        fit = answer["position_fit"]
        reason = answer["position_reason"].strip()
        interpretation = answer["interpretation"].casefold()
        ending_target = answer["ending_target"].strip()

        if len(reason) < 12:
            flags.append(f"Позиция «{title}»: слишком кратко объяснено соответствие карты позиции.")
        if fit in {"tension", "unclear"}:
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

        if position_id == "what_ends":
            if not ending_target:
                flags.append(
                    f"Позиция «{title}»: модель не назвала конкретное состояние или процесс, "
                    "который заканчивается."
                )
            else:
                target_roots = content_roots(ending_target)
                interpretation_roots = content_roots(interpretation)
                meaning_roots = content_roots(
                    fact.get("meaning", "") + " " + " ".join(fact.get("keywords", []))
                )
                matched_roots = target_roots & interpretation_roots
                minimum_matches = max(1, (len(target_roots) + 1) // 2)
                if not target_roots or len(matched_roots) < minimum_matches:
                    flags.append(
                        f"Позиция «{title}»: заявленная цель завершения недостаточно "
                        "отражена в самой интерпретации."
                    )
                supported_target_roots = target_roots & meaning_roots
                if not target_roots or len(supported_target_roots) < minimum_matches:
                    flags.append(
                        f"Позиция «{title}»: названное завершение не подтверждается "
                        "значением или ключевыми словами выпавшей карты."
                    )
        elif ending_target:
            flags.append(
                f"Позиция «{title}»: поле ending_target заполнено не для позиции «Что закончится?»."
            )

    return list(dict.fromkeys(flags))
