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
    r"за\s+котор\w*\s+(?:следу\w*|последу\w*)|после\s+чего|в\s+итоге|затем|последовательно|"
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


SYNTHESIS_UNSUPPORTED_CAUSAL_PATTERN = re.compile(
    r"\b(?:привел[аои]?\s+к|привело\s+к|приводит\s+к|из-за|потому\s+что|"
    r"поэтому|так\s+как|вследствие|благодаря|в\s+результате|итогом\s+станет|"
    r"что\s+(?:провоцирует|мешает|затрудняет|помогает|требует|обусловливает)|"
    r"(?:создал[аои]?|привел[аои]?|вызвал[аои]?|провоцир\w*|меша\w*|затрудня\w*|помога\w*)|"
    r"(?:создал[аои]?|заложил[аои]?)\s+(?:основу|фундамент|почву)|"
    r"созда[её]т\s+(?:напряжение|барьер|риск|основу|фундамент)|"
    r"это\s+(?:позволит|поможет|привед[её]т|восстановит)|что\s+позволит|"
    r"позволит\s+(?:получить|прийти|достичь|увидеть|сформировать|сохранить)|"
    r"открыва\w*\s+шанс|усугубля\w*|обостря\w*|усилива\w*|"
    r"\bпроявля\w*\s+как\b|\bпредлагает\s+(?:найти|путь|способ)\b|"
    r"\bтребу\w*\s+пересмотр\w*\s+через\b|"
    r"(?:^|[,;]\s*)а\s+затем\b|\bзатем\b|\bпосле\s+этого\b|\bвслед\s+за\s+этим\b|"
    r"\bза\s+котор\w*\s+последу\w*|"
    r"позволя(?:ет|ют)\s+(?:начать|перейти|прийти|достичь|получить|сохранить)|"
    r"поможет\s+(?:преодолеть|получить|создать|достичь|сохранить)|"
    r"благоприятствует\s+|способн[аоы]?\s+(?:преодолеть|предотвратить|обеспечить)|"
    r"подтолкн[её]т\s+к|толкн[её]т\s+к|привести\s+к|путь\s+от\s+[^.!?]{1,120}\s+"
    r"(?:через\s+[^.!?]{1,80}\s+)?к\s+|станет\s+ключом\s+к|ключ[её]м\s+к\s+"
    r"(?:выходу|успеху|решению|результату)|чтобы\s+затем|следств\w*\s+станет|"
    r"становится\s+причиной|готовит\s+почву|находится\s+под\s+влиянием|"
    r"находятся\s+под\s+влиянием|под\s+влиянием|перераст\w*\s+в|"
    r"путь\s+(?:к\s+[^.!?]{1,100}\s+)?через\s+|"
    r"(?:построить|создать|наладить|достичь|получить)\w*[^.!?]{0,100}\s+через\s+|"
    r"без\s+[^.!?]{1,100}\s+может\s+(?:быстро\s+)?(?:угаснуть|ослабнуть|исчезнуть)|"
    r"влия(?:ет|ют)\s+на|созда(?:ёт|ют)\s+(?:риск|напряжение|условия|фон)|"
    r"\b(?:может|будет|станет|позволит|поможет|улучшится|укрепится|"
    r"возможно|вероятно|ожидается)\b"
    r"[^.!?]{0,100}\bесли\b|"
    r"\bесли\b[^.!?]{0,100}\b(?:может|будет|станет|позволит|поможет|"
    r"возможно|вероятно|ожидается)\b|"
    r"\b(?:может\s+)?измениться\s+через\b|\bможно\s+изменить\s+через\b|"
    r"прояв(?:иться|ляется|ятся)\s+через)",
    re.IGNORECASE,
)
SYNTHESIS_BANNED_TEMPLATE_PATTERN = re.compile(
    r"\bв\s+раскладе\s+соседствуют\b",
    re.IGNORECASE,
)


def validate_synthesis_causal_overreach(text: str) -> list[dict]:
    """Block direct causal storytelling between separate card positions."""
    match = SYNTHESIS_UNSUPPORTED_CAUSAL_PATTERN.search(str(text or ""))
    if not match:
        return []
    excerpt = str(text).strip()
    return [
        {
            "excerpt": excerpt[:220],
            "reason": (
            "Синтез содержит неподтверждённую причинную или следственную формулировку. "
            "Оставьте смысловое сопоставление или контраст; не превращайте темы карт "
            "в неподтверждённое объяснение причин и последствий."
            ),
        }
    ]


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
        connector_prefix = prose[max(0, match.start() - 12) : match.start()]
        if match.group(0).casefold().startswith("меш") and re.search(
            r"\bне\s+$", connector_prefix, re.IGNORECASE
        ):
            # A negative question/claim denies or tests an effect; it does not
            # assert an unsupported causal link.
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


def position_causality_severity(issue: dict, facts: dict) -> str:
    """Use the position's role without excusing causal claims unsupported by the card."""
    fact: dict = next(
        (item for item in facts["positions"] if item["position_id"] == issue["position_id"]),
        {},
    )
    role = " ".join(
        str(fact.get(key, ""))
        for key in ("position_title", "position_focus", "response_contract")
    ).casefold().replace("ё", "е")
    if re.search(r"прошл|настоящ|сейчас|текущ", role):
        return "review"

    predictive_or_action_role = bool(
        re.search(
            r"будущ|развити|итог|результат|перспектив|к чему|препятств|что мешает|"
            r"помех|риск|совет|что делать|следующ(?:ий|его) шаг|как поступить|"
            r"вероятн(?:ый|ого) исход|что может произойти",
            role,
        )
    )
    if not predictive_or_action_role:
        return "review"

    # A future/obstacle/advice role may legitimately express a consequence,
    # but at least one substantive concept in that causal clause must still
    # be grounded in the selected card's verified meaning.
    meaning_terms = {
        token[:6]
        for token in re.findall(r"[а-яё]{6,}", str(fact.get("meaning", "")).casefold())
    }
    excerpt_terms = {
        token[:6]
        for token in re.findall(r"[а-яё]{6,}", str(issue.get("excerpt", "")).casefold())
    }
    generic_terms = {
        "может", "могут", "будет", "будут", "котор", "этого", "этот", "таким",
        "такая", "такое", "потому", "резуль", "ситуа", "позици", "карта",
    }
    grounded_overlap = (meaning_terms & excerpt_terms) - generic_terms
    return "info" if grounded_overlap else "review"


PERSON_STATE_TITLE_PATTERN = re.compile(
    r"^(?:вы|партн[её]р|отношени[яй]|пара|вы\s*/\s*ваш\s+подход|надежды\s+и\s+страхи)$",
    re.IGNORECASE,
)
PERSON_STATE_FOCUS_PATTERN = re.compile(
    r"что\s+вас\s+(?:связывает|разделяет|объединяет)|"
    r"состояние\s+(?:человека|связи|отношений|пары)|"
    r"куда\s+движутся\s+отношения|"
    r"(?:ваши|его|ее|их)\s+(?:чувства|ожидания|опасения|намерения)|"
    r"надежды\s+и\s+страхи|"
    r"где\s+(?:я|вы)\s+сейчас",
    re.IGNORECASE,
)
PERSON_STATE_QUALIFICATION_PATTERN = re.compile(
    r"стоит\s+проверить\s*,?\s*не|не\s+обязательно\s+(?:что\s+)?(?:оба|обоих)|"
    r"(?:карта|прочтение|символическ\w*)[^.!?]{0,100}\bможет\s+"
    r"(?:указывать|проявлять|описывать|говорить|показывать)|"
    r"(?:возможно|вероятно|скорее)[^.!?]{0,100}"
    r"(?:карта|прочтение|символическ\w*|партн[её]р|чувств\w*|отношени\w*|"
    r"одного\s+из\s+партн[её]ров|вас\s+(?:связыва\w*|объединя\w*|разделя\w*))|"
    r"(?:партн[её]р|вы|человек|отношени[яй]|один\s+из\s+партн[её]ров)"
    r"[^.!?]{0,80}\bможет\s+(?:(?:не|иногда|возможно)\s+)?"
    r"[а-яё]+(?:ть|ти|чь)(?:ся|сь)?\b|"
    r"одного\s+из\s+партн[её]ров",
    re.IGNORECASE,
)
PERSON_STATE_DIRECT_ASSERTION_PATTERN = re.compile(
    r"\b(?:партн[её]р|вы|он|она|человек|отношени[яй]|пара)\s+"
    r"(?:облада\w*|исход\w*|хоч\w*|стрем\w*|готов\w*|испытыва\w*|чувству\w*|"
    r"намерен\w*|счита\w*|цен\w*|бо\w*|избега\w*|привык\w*|демонстрир\w*|"
    r"проявля\w*|предпочита\w*|уме\w*|способ\w*|стро\w*ся|основан\w*|"
    r"держ\w*ся|сохраня\w*|выбира\w*|относ\w*ся|склон\w*|настроен\w*|"
    r"осторожен\w*|заинтересован\w*|уверен\w*)|"
    r"\b(?:ему|ей|им)\s+(?:важно|хочется|нужно)\s+"
    r"(?:сохран\w*|получ\w*|избеж\w*|добит\w*|поддерж\w*)|"
    r"\bвас\s+(?:связыва\w*|объединя\w*|разделя\w*)|"
    r"\b(?:ваша|его|ее|их)\s+позици[яи]\s+"
    r"(?:сейчас\s+|уже\s+|сегодня\s+)?"
    r"(?:закреплен\w*|основан\w*|характеризу\w*|определя\w*)",
    re.IGNORECASE,
)
RELATIONAL_QUESTION_PATTERN = re.compile(
    r"отношени\w*|партн[её]р|пара|близк\w* человек|друг\w*|примирен\w*|"
    r"разговор\w*|диалог\w*|общени\w*|взаимодейств\w*|команд\w*|коллег\w*",
    re.IGNORECASE,
)
PERSONAL_MUTUAL_CLAIM_PATTERN = re.compile(
    r"обеих сторон|обе стороны|оба партн[её]ра|обоюдн\w*|"
    r"взаимн\w*\s+(?:притяжени\w*|любов\w*|готовност\w*|чувств\w*)|"
    r"готовност\w*\s+обеих сторон|партн[её]р\s+(?:чувству\w*|хочет|стремится|"
    r"готов\w*|проявляет)|партн[её]р.{0,45}(?:чувств\w*|намерени\w*|ожидани\w*)|"
    r"коллег\w*\s+(?:счита\w*|дума\w*|ожида\w*|хотят|готов\w*)",
    re.IGNORECASE,
)


def is_person_state_position(fact: dict) -> bool:
    """Return whether the position actually describes a person or relationship state."""
    title = str(fact.get("position_title", "")).strip().casefold().replace("ё", "е")
    focus = str(fact.get("position_focus", "")).casefold().replace("ё", "е")
    is_person_state = bool(
        PERSON_STATE_TITLE_PATTERN.fullmatch(title)
        or PERSON_STATE_FOCUS_PATTERN.search(f"{title}. {focus}")
    )
    if "где вы сейчас" in focus and "работ" in focus:
        return False
    return is_person_state


def validate_person_state_qualification(positions: list[dict], facts: dict) -> list[dict]:
    """Require an explicit uncertainty marker when a position describes a person or bond."""
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    question = str(facts.get("question", ""))
    relational_question = bool(RELATIONAL_QUESTION_PATTERN.search(question))
    issues: list[dict] = []
    for answer in positions:
        fact = fact_by_id.get(answer["position_id"], {})
        prose = str(answer.get("interpretation", "")).strip()
        contextual_person_claim = relational_question and bool(
            PERSONAL_MUTUAL_CLAIM_PATTERN.search(prose)
        )
        if not is_person_state_position(fact) and not contextual_person_claim:
            continue
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", prose)
            if sentence.strip()
        ]
        has_unqualified_direct_claim = False
        for sentence in sentences:
            claims = list(PERSON_STATE_DIRECT_ASSERTION_PATTERN.finditer(sentence))
            if relational_question:
                claims.extend(PERSONAL_MUTUAL_CLAIM_PATTERN.finditer(sentence))
            for claim in claims:
                prefix = sentence[max(0, claim.start() - 90) : claim.start()]
                local_qualification = re.search(
                    r"\b(?:возможно|вероятно|скорее\s+всего|по\s+карте|"
                    r"один\s+из\s+вариантов|возможная\s+общая\s+тема|"
                    r"возможный\s+источник\s+дистанции|символическая\s+тема\s+прошлого)\b|"
                    r"\bне\s+да[её]т\s+достаточн\w+\s+(?:опор\w+|основан\w*)\b|"
                    r"(?:стоит|можно|полезно)\s+(?:проверить|сверить|уточнить)"
                    r"[^.!?]{0,60}\bкак\b|"
                    r"(?:карта|прочтение|символическ\w*)[^.!?]{0,70}"
                    r"\b(?:может|скорее)\s+"
                    r"(?:указывать|описывать|показывать|говорить)\b",
                    prefix,
                    re.IGNORECASE,
                )
                if not local_qualification:
                    has_unqualified_direct_claim = True
                    break
            if has_unqualified_direct_claim:
                break
        # A person/relationship position does not require a hedge when the
        # answer discusses only a symbolic theme and makes no claim about a person.
        if not has_unqualified_direct_claim:
            continue
        title = fact.get("position_title") or answer["position_id"]
        issues.append(
            {
                "position_id": answer["position_id"],
                "position_title": title,
                "reason": (
                    f"Позиция «{title}» описывает человека или отношения без явной оговорки. "
                    "Добавьте вероятностную формулировку: карта может указывать на такую "
                    "возможность, но не устанавливает черту характера, чувство или факт."
                ),
            }
        )
    return issues


PAST_BIOGRAPHICAL_CLAIM_PATTERN = re.compile(
    r"\b(?:прошл\w*|предыдущ\w*|прежн\w*)\s+"
    r"(?:опыт|колебан\w*|сомнен\w*|решен\w*|выбор\w*|чувств\w*|переживан\w*)|"
    r"\b(?:выбор|решение|поступок|действие)\b[^.!?]{0,90}"
    r"\b(?:сделан\w*|принят\w*|под\s+влиянием|продиктован\w*)|"
    r"\bопыт\b[^.!?]{0,70}\b(?:колебан\w*|сомнен\w*|страх\w*|разлад\w*)|"
    r"\bв\s+прошлом\b[^.!?]{0,90}"
    r"\b(?:сомнен\w*|страх\w*|разлад\w*|колебан\w*|склонност\w*|привычк\w*)|"
    r"\b(?:ранее|раньше|когда-то|в\s+прошлом)\b[^.!?]{0,90}"
    r"\b(?:возник\w*|был\w*|произош\w*|случил\w*|появил\w*|сформиров\w*)|"
    r"\bпредшеств\w*\s+(?:текущ\w*|нынешн\w*)\s+(?:ситуац\w*|этап\w*)|"
    r"\bчто\s+было\s+(?:принято|сделано|выбрано)\s+(?:ранее|раньше)\b|"
    r"\b(?:мог|могла|могли|могло|может)\s+(?:дать|положить)\s+начало\b|"
    r"\b(?:мог|могла|могли|могло|может)\s+"
    r"(?:возникнуть|начаться|появиться|проявиться|проявляться|сформировать|создать|вызвать|"
    r"обусловить|привести|повлиять|"
    r"сопровождать|подтолкнуть|быть)\b|"
    r"\bв\s+начале\s+(?:отношен\w*|общен\w*|знакомств\w*|истории\s+пары)\b|"
    r"\b(?:котор\w*\s+)?(?:когда-то\s+)?"
    r"(?:подтолкнул\w*|привел\w*|заставил\w*|побудил\w*)|"
    r"\b(?:вы|партн[её]р|пара|отношени[яй])\s+"
    r"(?:когда-то\s+|раньше\s+|в\s+прошлом\s+)?"
    r"(?:пережил\w*|выбрали|решили|сделали|начали|расстались|встретились|"
    r"отказались|согласились|поссорились|помирились)\b",
    re.IGNORECASE,
)


def validate_past_biographical_claims(positions: list[dict], facts: dict) -> list[dict]:
    """Reject reconstructed life events in positions whose role is the past."""
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    issues: list[dict] = []
    for answer in positions:
        fact = fact_by_id.get(answer["position_id"], {})
        title = str(fact.get("position_title", ""))
        focus = str(fact.get("position_focus", ""))
        role = f"{title} {focus}".casefold().replace("ё", "е")
        if not re.search(r"прошл|что привело|корни ситуации|история пары", role):
            continue
        prose = re.sub(
            r"^\*\*[^*]+\*\*\s*",
            "",
            str(answer.get("interpretation", "")),
        )
        match = None
        for candidate in PAST_BIOGRAPHICAL_CLAIM_PATTERN.finditer(prose):
            sentence_start = max(
                prose.rfind(".", 0, candidate.start()),
                prose.rfind("!", 0, candidate.start()),
                prose.rfind("?", 0, candidate.start()),
                prose.rfind(";", 0, candidate.start()),
            ) + 1
            sentence_prefix = prose[sentence_start : candidate.start()]
            if re.search(r"символическая\s+тема\s+прошлого", sentence_prefix, re.IGNORECASE):
                claim_excerpt = candidate.group(0)
                if not re.search(
                    r"\b(?:вы|ваш\w*|пользователь|партн[её]р|пара|отношени[яй])\b",
                    claim_excerpt,
                    re.IGNORECASE,
                ) and not re.search(
                    r"\b(?:когда-то\s+подтолкнул\w*|"
                    r"(?:сделан\w*|принят\w*)\s+под\s+влиянием|"
                    r"(?:мог|могла|могли|могло|может)\s+"
                    r"(?:дать\s+начало|положить\s+начало|возникнуть|начаться|появиться|"
                    r"проявиться|проявляться|сформировать|создать|"
                    r"вызвать|обусловить|привести|"
                    r"повлиять|сопровождать|подтолкнуть|подтолкнул\w*|быть))\b",
                    claim_excerpt,
                    re.IGNORECASE,
                ):
                    continue
            match = candidate
            break
        if match is None:
            continue
        issues.append(
            {
                "position_id": answer["position_id"],
                "position_title": title,
                "excerpt": prose[max(0, match.start() - 45) : min(len(prose), match.end() + 55)],
                "reason": (
                    f"Позиция «{title}» реконструирует конкретный прошлый опыт, решение или "
                    "эпизод жизни, которого нет во входных данных. Оставьте символическую "
                    "тему карты без утверждения, что такой эпизод действительно был."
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


def validate_card_meaning_polarity(positions: list[dict], facts: dict) -> list[dict]:
    """Flag explicit positive outcomes that reverse a qualified negative card meaning."""
    fact_by_id = {item["position_id"]: item for item in facts.get("positions", [])}
    conflicts = (
        (
            re.compile(
                r"(?:независимост\w*\s+под\s+вопросом|"
                r"благополучие\s+держится\s+на\s+чужих\s+ресурсах)",
                re.I,
            ),
            re.compile(
                r"\b(?:обрет\w*|сохран\w*|достиг\w*|обеспеч\w*)[^.!?;]{0,45}"
                r"\b(?:независимост\w*|самостоятельност\w*)",
                re.I,
            ),
        ),
        (
            re.compile(r"финансов\w*\s+нестабильност\w*", re.I),
            re.compile(
                r"\b(?:обрет\w*|сохран\w*|достиг\w*|обеспеч\w*)[^.!?;]{0,45}"
                r"\b(?:финансов\w*\s+устойчив\w*|устойчив\w*\s+благополуч\w*)",
                re.I,
            ),
        ),
    )
    issues = []
    for answer in positions:
        fact = fact_by_id.get(str(answer.get("position_id", "")), {})
        meaning = str(fact.get("meaning", ""))
        prose = str(answer.get("interpretation", ""))
        for negative_meaning, positive_claim in conflicts:
            if negative_meaning.search(meaning):
                match = positive_claim.search(prose)
                if match and not re.search(
                    r"\b(?:риск|опасн\w*|угроз\w*|потер\w*|под\s+вопросом)\b",
                    match.group(0),
                    re.I,
                ):
                    issues.append(
                        {
                            "position_id": answer["position_id"],
                            "excerpt": prose[max(0, match.start() - 35) : match.end() + 35],
                            "reason": (
                                "Трактовка формулирует положительный итог, который может "
                                "противоречить оговорённому или нестабильному аспекту "
                                "проверенного значения карты. Сверьте вывод с полным значением."
                            ),
                        }
                    )
                    break
    return issues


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
            and not re.search(r"что вас связывает|что объединяет|что сближает", focus)
            and not re.search(r"скрытая возможность", title.casefold())
        )
        hidden_opportunity_position = bool(
            re.search(r"скрытая возможность", title.casefold())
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
        connection_position = bool(
            re.search(r"что вас связывает|что объединяет|что сближает", focus)
        )
        if connection_position and fit == "unclear" and re.search(
            r"не\s+да[её]т\s+достаточн\w+\s+опор\w*[^.!?]{0,60}"
            r"тем\s*,?\s+что\s+вас\s+объедин\w*",
            prose,
            re.IGNORECASE,
        ):
            # The deterministic connection fallback already explains the
            # uncertainty and adds its own explicit review flag. Do not emit
            # a duplicate generic `position_fit=unclear` warning.
            role_evidence_found = True
        goal_position = not connection_position and bool(
            re.search(r"цель|к чему стрем|желаем\w* результат|чего хотите", focus)
        )
        negative_terms = (
            r"меша|помех|препятств|огранич|риск|конфликт|потер|задерж|страх|давлен|нехват|сопротив|"
            r"поверхност|завышенн|неудовлетвор|разочар|сомнительн|неоправдан|несоответ|"
            r"зависим|недостат|неясн|иллюз|обман|перегруз|тревог|уязвим|напряж|"
            r"разноглас|расхожд|закрытост|недовер|дистанц|тупик|нереш|неравн|противореч|"
            r"непризнан|халат|нечест|вражд|искаж|самодовольств|жадност|устал|истощ|выгоран|тормоз"
        )
        supportive_terms = (
            r"помога|поддерж|ресурс|опор|возможност|содейств|сильн\w* сторон|способност|"
            r"нейтрализ|замечать\s+чужое\s+влияние|не\s+подавлять\s+чувств|"
            r"самостоятельно\s+принимать\s+решени|не\s+поддава\w*|"
            r"сохранить\s+свою\s+позици|сохранять\s+самостоятельност|"
            r"не\s+уходить\s+в\s+сожален|увидеть\s+и\s+принять|"
            r"сосредоточ\w*|сфокусирова\w*|обратить\s+внимание|"
            r"пересмотр\w*\s+стратеги|принять\s+то,?\s+что\s+остал"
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
        if hidden_opportunity_position:
            opportunity_terms = (
                r"возможност|ресурс|шанс|опор|конструктивн|польз|содейств|поддерж|"
                r"открыва\w*\s+путь|можно\s+использовать"
            )
            if re.search(opportunity_terms, prose):
                role_evidence_found = True
            else:
                flags.append(
                    f"Позиция «{title}»: не названа конструктивная возможность или ресурс."
                )
                role_issue_added = True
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


def validate_position_contract_conflicts(positions: list[dict], facts: dict) -> list[dict]:
    """Detect clear reversals where a help answer describes an obstacle or vice versa."""
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    issues: list[dict] = []
    obstacle_claim = re.compile(
        r"\b(?:меша\w*|препятств\w*|затрудня\w*|блокир\w*|разделя\w*|отдаля\w*|"
        r"снижа\w*|ослабля\w*|ограничива\w*|подрыва\w*|лишает|"
        r"главное препятствие|основная помеха)\b",
        re.IGNORECASE,
    )
    support_claim = re.compile(
        r"\b(?:вашим ресурсом|главным ресурсом|источником помощи|помогает|поддерживает|"
        r"становится опорой|служит опорой|становится ресурсом|является ресурсом|"
        r"связыва\w*|объединя\w*|сближа\w*)\b",
        re.IGNORECASE,
    )
    obstacle_denial = re.compile(
        r"(?:явного|очевидного|заметного)\s+препятств\w*\s+нет|"
        r"препятств\w*\s+(?:отсутствует|не\s+видно)",
        re.IGNORECASE,
    )
    explicit_risk = re.compile(
        r"риск|опасност\w*|избыт\w*|чрезмер\w*|тенев\w*|провер\w*|"
        r"может\s+помешать|стоит\s+учесть",
        re.IGNORECASE,
    )
    opportunity_claim = re.compile(
        r"возможност\w*|ресурс\w*|шанс\w*|опор\w*|конструктивн\w*|"
        r"можно\s+использовать|открыва\w*\s+путь",
        re.IGNORECASE,
    )
    connection_obstacle_claim = re.compile(
        r"\b(?:страх\w*|самоограничен\w*|резкост\w*|агресси\w*|конфликт\w*|"
        r"спор\w*|недовер\w*|разлад\w*|расхожд\w*|недопониман\w*)\b",
        re.IGNORECASE,
    )
    connection_uncertainty_disclaimer = re.compile(
        r"(?:не\s+да[её]т|нет)[^.!?]{0,80}(?:достаточн\w+\s+)?"
        r"(?:опор\w+|основан\w*)[^.!?]{0,80}"
        r"(?:общ\w+\s+(?:точк\w+\s+соприкосновен\w*|тем\w*)|"
        r"тем\w*\s*,?\s+что\s+вас\s+(?:объедин|связыва)\w*)",
        re.IGNORECASE,
    )
    connection_theme_assertion = re.compile(
        r"\b(?:возможная\s+общая\s+тема|общая\s+точка\s+соприкосновения)\b",
        re.IGNORECASE,
    )
    result_action = re.compile(
        r"проверь\w*|проверить|обсуд\w*|обсудить|согласу\w*|согласовать|сохраня\w*|пересмотр\w*|пересмотреть|"
        r"определ\w*|определить|выбер\w*|выбрать|планиру\w*|планировать|договор\w*|договориться|обознач\w*|обозначить|"
        r"сосредоточ\w*|использу\w*|использовать|опирай\w*|учитыва\w*|учесть|"
        r"сверить|оценить|рассчитать|распределить|составить|сравнить|уточнить|выяснить|выделить|записать|делегировать|отслеживать|"
        r"стоит\s+(?:обсудить|проверить|согласовать|пересмотреть|определить)|"
        r"попробуйте|можно\s+(?:начать|обсудить|проверить|согласовать)",
        re.IGNORECASE,
    )
    help_action = re.compile(
        r"выработ\w*|формир\w*|развива\w*|практиков\w*|отделя\w*|сверя\w*|"
        r"обсужда\w*\s+разногласия\s+по\s+существу|искать\s+честн\w*\s+решени\w*|"
        r"договориться\s+о\s+честн\w*\s+правил\w*|"
        r"не\s+принимать|не\s+поддаваться|сохранять\s+самостоятельность|"
        r"опираться\s+на\s+собственн|"
        r"(?:стоит|важно|нужно|можно|необходимо|попробуйте|попробуй)[^.!?]{0,45}"
        r"отстоять\s+(?:свои\s+)?границ\w*|"
        r"(?:учиться|научиться|учитесь)\s+отстаивать\s+(?:свои\s+)?границ\w*|"
        r"принимать\s+решения\s+самостоятельно|"
        r"полезно[^.!?]{0,45}обозначить\s+(?:свою|собственную)\s+позици\w*|"
        r"полезно[^.!?]{0,45}обозначать\s+свои\s+чувств\w*|"
        r"полезно[^.!?]{0,45}определить\s+один\s+ближайший\s+шаг|"
        r"проверить\s+предложен\w*\s+по\s+своим\s+целям",
        re.IGNORECASE,
    )
    chronological_past_claim = re.compile(
        r"\b(?:в\s+прошлом|раньше|ранее|недавнее\s+прошлое|"
        r"предшествующ\w*\s+период\w*)\b",
        re.IGNORECASE,
    )

    def has_obstacle_assertion(text: str) -> bool:
        """Ignore a negated/questioned risk check; it is not an asserted obstacle."""
        for match in obstacle_claim.finditer(text):
            prefix = text[max(0, match.start() - 48) : match.start()]
            suffix = text[match.end() : match.end() + 16]
            if re.search(r"\bне\s+(?:обязательно\s+)?$", prefix, re.IGNORECASE):
                continue
            if re.match(r"\s+ли\b", suffix, re.IGNORECASE):
                continue
            return True
        return False

    for answer in positions:
        fact = fact_by_id.get(answer["position_id"], {})
        title = str(fact.get("position_title", ""))
        focus = f"{title} {fact.get('position_focus', '')}".casefold()
        prose = str(answer.get("interpretation", ""))
        crossing_position = bool(
            re.search(r"пересеч|помощь или помеха|что вызывает или усложняет", focus)
        )
        connection_position = bool(
            re.search(r"что вас связывает|что объединяет|что сближает", focus)
        )
        help_position = bool(
            re.search(r"что помогает|источник помощи|ресурс|поддержка", focus)
        ) and not crossing_position
        obstacle_position = bool(
            re.search(r"препятств|что мешает|помех|что вас разделяет", focus)
        ) and not crossing_position and not connection_position
        separation_position = bool(
            re.search(r"что вас разделяет|что отдаляет|источник дистанции", focus)
        )
        basis_position = bool(
            re.search(r"\bоснова\b|фундаментальн\w*\s+фактор|фундамент\s+ситуации", focus)
        )
        hidden_opportunity_position = bool(re.search(r"скрытая возможность", focus))
        result_action_position = bool(
            re.search(r"\bрезультат\b", title, re.IGNORECASE)
            and re.search(r"практическ\w*\s+подход|действие\s+из\s+значения", focus, re.IGNORECASE)
        )
        if basis_position and chronological_past_claim.search(prose):
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "reason": (
                        f"Позиция «{title}» спрашивает о фундаментальном факторе ситуации, "
                        "но трактовка описывает хронологическое прошлое. Назовите основу или "
                        "условие, на котором держится ситуация, а не временной этап."
                    ),
                }
            )
        elif (
            help_position
            and has_obstacle_assertion(prose)
            and not support_claim.search(prose)
            and not help_action.search(prose)
        ):
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "reason": (
                        f"Позиция «{title}» спрашивает о помощи, но трактовка описывает "
                        "препятствие. Нельзя отправлять без исправления ответа по роли позиции."
                    ),
                }
            )
        elif (
            obstacle_position
            and support_claim.search(prose)
            and not has_obstacle_assertion(prose)
        ):
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "reason": (
                        f"Позиция «{title}» спрашивает о препятствии, но трактовка описывает "
                        "ресурс или поддержку. Нельзя отправлять без исправления ответа "
                        "по роли позиции."
                    ),
                }
            )
        elif (
            connection_position
            and (
                has_obstacle_assertion(prose)
                or connection_obstacle_claim.search(prose)
            )
            and not support_claim.search(prose)
            and not (
                answer.get("position_fit") == "unclear"
                and connection_uncertainty_disclaimer.search(prose)
                and not connection_theme_assertion.search(prose)
            )
        ):
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "reason": (
                        f"Позиция «{title}» спрашивает о том, что связывает, "
                        "но трактовка описывает источник дистанции."
                    ),
                }
            )
        elif (
            separation_position
            and support_claim.search(prose)
            and not has_obstacle_assertion(prose)
        ):
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "reason": (
                        f"Позиция «{title}» спрашивает о том, что разделяет, "
                        "но трактовка описывает то, что объединяет."
                    ),
                }
            )
        elif (
            hidden_opportunity_position
            and has_obstacle_assertion(prose)
            and not opportunity_claim.search(prose)
        ):
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "reason": (
                        f"Позиция «{title}» спрашивает о конструктивной возможности, "
                        "но трактовка повторяет препятствие или затруднение."
                    ),
                }
            )
        elif result_action_position and not result_action.search(prose):
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "reason": (
                        f"Позиция «{title}» просит практический подход или действие, "
                        "но трактовка только описывает риск или возможный итог. "
                        "Добавьте конкретный шаг, выведенный из значения карты."
                    ),
                }
            )
        elif (
            obstacle_position
            and obstacle_denial.search(prose)
            and not explicit_risk.search(prose)
        ):
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "reason": (
                        f"Позиция «{title}» не должна ограничиваться отрицанием препятствия; "
                        "назовите возможную теневую сторону карты или риск, "
                        "который стоит проверить."
                    ),
                }
            )
    return issues


MONTHLY_SPECIFIC_EVENT_PATTERN = re.compile(
    r"\b(?:может\s+)?(?:возникнуть|возникать|возникнет|возникнут|возникает|возникают|"
    r"появиться|появится|появятся|вспыхнуть|вспыхнет|станет|станут|будет|будут|"
    r"произойти|произойд[её]т|начаться|начн[её]тся)\b|"
    r"\b(?:может|могут)\s+(?:разрушить|сломать|обрушить|расчистить|открыть|изменить)\b|"
    r"\bмесяц\s+(?:может\s+)?(?:принести|принес[её]т|дать|даст|открыть|откроет|"
    r"подарить|подарит|обеспечить|обеспечит)\b|"
    r"\b(?:появиться|появится|состояться|состоится|исполниться|исполнится|"
    r"принести|принес[её]т|получить|получите|ощутить|ощутим|вспыхнуть|вспыхнет)\b"
    r"[^.!?]{0,80}\b(?:человек|партн[её]р|встреч\w*|приглашен\w*|новост\w*|"
    r"достат\w*|денеж\w*|желан\w*|вдохновен\w*|воспоминан\w*)\b|"
    r"\b(?:человек|партн[её]р|встреч\w*|приглашен\w*|новост\w*|достат\w*|"
    r"денеж\w*|желан\w*|роман\w*|знакомств\w*)\b[^.!?]{0,80}"
    r"\b(?:может|вероятн\w*|ожида[её]тся|предстоит|состоится)\b|"
    r"\b(?:возможн\w*|ожидаем\w*)\s+(?:резк\w*\s+)?"
    r"(?:перемен\w*|встреч\w*|событ\w*|поступлен\w*|знакомств\w*)\b|"
    r"\bвозмож\w*\s+вспышк\w*\s+(?:вдохновен\w*|чувств\w*)\b|"
    r"\bвспыхива\w*\s+(?:вдохновен\w*|роман\w*|чувств\w*)\b|"
    r"\bпосеян\w*\s+начина\w*\s+раст\w*",
    re.IGNORECASE,
)
MONTHLY_AGENT_PATTERN = re.compile(
    r"\b(?:перв\w*|втор\w*|трет\w*|четв[её]рт\w*|пят\w*|шест\w*|седьм\w*|"
    r"восьм\w*|девят\w*|десят\w*|одиннадцат\w*|двенадцат\w*|\d{1,2})\s+"
    r"месяц\w*\s+(?:может\s+)?(?:быть\s+)?"
    r"(?:принес\w*|треб\w*|ста\w*|раскро\w*|откро\w*|даст|потребу\w*|"
    r"вывед\w*|позвол\w*|отмеч\w*|характеризу\w*)\b|"
    r"\bв\s+(?:перв\w*|втор\w*|трет\w*|четв[её]рт\w*|пят\w*|шест\w*|седьм\w*|"
    r"восьм\w*|девят\w*|десят\w*|одиннадцат\w*|двенадцат\w*)\s+"
    r"месяц\w*\s+(?:может\s+)?(?:появ\w*|возник\w*|начн\w*|буд\w*|"
    r"состо\w*|получ\w*|исполн\w*)\b",
    re.IGNORECASE,
)


def validate_forecast_certainty(positions: list[dict], facts: dict) -> list[dict]:
    """Flag categorical future claims that are not qualified within the same sentence."""
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    forecast_role = re.compile(
        r"будущ|перспектив|итог|результат|куда движ|месяц\s+\d+|тема года|годовой|"
        r"\b(?:январ|феврал|март|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр)",
        re.IGNORECASE,
    )
    certainty = re.compile(
        r"\b(?:неизбежно|точно|гарантированно|исполнится|станете|станет|принес[её]т|"
        r"ожидается|произойд[её]т|получите|получит|будет|будут|начн[её]тся|"
        r"появится|появятся|ускорится|окажется|закончится|обещает|предвещает|"
        r"предстоит|потребует|вспыхнет|прид[её]т|наступит|оберн[её]тся|"
        r"вырастет|начн[её]т|обеспечит|позволит|откроет|возникнет|"
        r"открыва\w*\s+шанс|(?:шанс|возможность)\s+(?:начать|вернуть|восстановить))\b",
        re.IGNORECASE,
    )
    qualification = re.compile(
        r"может|возможно|возможен|возможна|вероятно|скорее|вероятн\w*|возможн\w*|есть\s+риск|"
        r"тенденц\w*|сценар\w*|предполож\w*",
        re.IGNORECASE,
    )
    issues: list[dict] = []
    for answer in positions:
        fact = fact_by_id.get(answer["position_id"], {})
        title = str(fact.get("position_title", ""))
        role = f"{title} {fact.get('position_focus', '')}"
        if not forecast_role.search(role):
            continue
        month_position = bool(
            re.search(
                r"\bмесяц\s+\d+\b|"
                r"\b(?:январ|феврал|март|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр)",
                role,
                re.IGNORECASE,
            )
        )
        prose = str(answer.get("interpretation", ""))
        for sentence in re.split(r"(?<=[.!?])\s+", prose):
            if month_position and (
                MONTHLY_AGENT_PATTERN.search(sentence)
                or MONTHLY_SPECIFIC_EVENT_PATTERN.search(sentence)
            ):
                excerpt = sentence.strip()
                issues.append(
                    {
                        "position_id": answer["position_id"],
                        "position_title": title,
                        "excerpt": excerpt[:220],
                        "reason": (
                            f"Позиция «{title}» делает месяц действующим лицом или описывает "
                            "конкретное событие вместо темы/состояния. Переформулируйте как "
                            "тему месяца или фокус в сфере вопроса, например «Тема месяца — …»."
                        ),
                    }
                )
                break
            match = certainty.search(sentence)
            chance_event = bool(
                re.search(
                    r"\b(?:шанс|возможность)\s+(?:начать|вернуть|восстановить)\b",
                    sentence,
                    re.IGNORECASE,
                )
            )
            if (
                not match
                or (qualification.search(sentence) and not chance_event)
                or re.search(r"\bбудет\s+зависеть\b", sentence, re.IGNORECASE)
            ):
                continue
            excerpt = sentence.strip()
            issues.append(
                {
                    "position_id": answer["position_id"],
                    "position_title": title,
                    "excerpt": excerpt[:220],
                    "reason": (
                        f"Позиция «{title}» формулирует возможное будущее "
                        "как установленное событие. "
                        "Смягчите прогноз или оставьте его как тенденцию, а не обещание."
                    ),
                }
            )
            break
    return issues


MONTHLY_LEARNING_DOMAIN_TERMS = (
    "обуч",
    "учеб",
    "материал",
    "знан",
    "навык",
    "практик",
    "экзамен",
    "курс",
    "лекц",
    "дисциплин",
    "преподав",
    "обратн",
    "оценк",
    "усво",
    "чтен",
    "запомин",
    "график",
    "распис",
    "проект",
    "исслед",
    "концентрац",
    "мотивац",
    "нагруз",
    "упражнен",
    "подготов",
    "задан",
    "урок",
    "занят",
    "информац",
)


def validate_monthly_question_alignment(positions: list[dict], facts: dict) -> list[dict]:
    """Flag monthly interpretations that never connect a learning question to learning."""
    question = str(facts.get("question", "")).casefold().replace("ё", "е")
    if not re.search(r"обуч|учеб|учиться|учебн", question):
        return []
    fact_by_id = {item["position_id"]: item for item in facts["positions"]}
    month_pattern = re.compile(
        r"\bмесяц\s+\d+\b|"
        r"\b(?:январ|феврал|март|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр)",
        re.IGNORECASE,
    )
    issues: list[dict] = []
    for answer in positions:
        fact = fact_by_id.get(answer["position_id"], {})
        role = f"{fact.get('position_title', '')} {fact.get('position_focus', '')}"
        if not month_pattern.search(role):
            continue
        prose = str(answer.get("interpretation", "")).casefold().replace("ё", "е")
        if any(term in prose for term in MONTHLY_LEARNING_DOMAIN_TERMS):
            continue
        issues.append(
            {
                "position_id": answer["position_id"],
                "position_title": fact.get("position_title", answer["position_id"]),
                "reason": (
                    "Месячная трактовка остаётся общей и не связывает тему карты с обучением. "
                    "Назовите один поддержанный значением аспект учёбы либо прямо обозначьте, "
                    "что карта не уточняет учебный аспект."
                ),
            }
        )
    return issues


FOREIGN_WRITING_SYSTEM_PATTERN = re.compile(
    r"[\u2e80-\u2eff\u3000-\u303f\u3040-\u30ff\u3100-\u312f"
    r"\u3130-\u318f\u31a0-\u31bf\u31f0-\u31ff\u3400-\u4dbf"
    r"\u4e00-\u9fff\uf900-\ufaff]"
)
RUSSIAN_COLLOCATION_DEFECTS = (
    re.compile(r"\bвам\s+разделя(?:ет|ют)\b", re.IGNORECASE),
    re.compile(r"\bдела\s+могут\s+валяться\b", re.IGNORECASE),
    re.compile(r"\bработать\s+с\s+умением\b", re.IGNORECASE),
    re.compile(r"\b(?:привычк\w*\s+)?полагать\s+на\b", re.IGNORECASE),
    re.compile(r"\bвозможен\s+нетерпени\w*\b", re.IGNORECASE),
    re.compile(r"\bотношений\s+отношений\b", re.IGNORECASE),
    re.compile(r"\bдело\s+может\s+броситься\s+на\s+полпути\b", re.IGNORECASE),
    re.compile(r"\bвам\s+может\s+проявля(?:ться|ться)\b", re.IGNORECASE),
    re.compile(r"\bокражена\b|\bрушине\b", re.IGNORECASE),
    re.compile(r"\bнайти\s+(?:свой\s+)?внутренний\s+наставник\b", re.IGNORECASE),
    re.compile(r"\bвозможен\s+облегчение\b", re.IGNORECASE),
    re.compile(r"\bиз-за\s+внутренней\s+стеной\b", re.IGNORECASE),
    re.compile(r"\bсамоконтрола\b", re.IGNORECASE),
    re.compile(r"\bприоритеты\s+могут\s+выпасть\s+из\s+рук\b", re.IGNORECASE),
    re.compile(r"\bдушевной\s+утешительности\b", re.IGNORECASE),
    re.compile(r"\bвам\s+разделяет\b", re.IGNORECASE),
    re.compile(r"\bвам\s+связывает\b", re.IGNORECASE),
    re.compile(r"\bв\s+прямой\s+положении\b", re.IGNORECASE),
    re.compile(r"\bизлишний\s+критиканство\b", re.IGNORECASE),
    re.compile(r"\bвозможно\s+внутреннее\s+разлад\b", re.IGNORECASE),
    re.compile(r"\bпридрыв\w*\b", re.IGNORECASE),
    re.compile(r"\bновым\s+весям\b", re.IGNORECASE),
    re.compile(r"\bвы\s+чувствуете\b[^.!?]{0,80}\bи\s+избегайте\b", re.IGNORECASE),
    re.compile(r"\bначатое\s+дело\s+брос(?:ится|иться)\s+на\s+полпути\b", re.IGNORECASE),
    re.compile(r"\bв\s+партн[её]ра\s+может\s+проявля\w*\b", re.IGNORECASE),
    re.compile(r"\bработ\w*\s+с\s+вести\b", re.IGNORECASE),
)


def validate_prose_language_integrity(fields: dict[str, str]) -> list[dict]:
    """Catch high-confidence script contamination and recurring Russian defects."""
    issues: list[dict] = []
    for field, raw_text in fields.items():
        text = str(raw_text or "")
        foreign = FOREIGN_WRITING_SYSTEM_PATTERN.search(text)
        if foreign:
            issues.append(
                {
                    "field": field,
                    "code": "foreign_script_contamination",
                    "severity": "blocker",
                    "excerpt": text[max(0, foreign.start() - 35) : foreign.end() + 35],
                    "reason": (
                        f"Поле «{field}» содержит символы посторонней письменности. "
                        "Замените случайную вставку полноценной русской формулировкой."
                    ),
                }
            )
        for pattern in RUSSIAN_COLLOCATION_DEFECTS:
            match = pattern.search(text)
            if match:
                issues.append(
                    {
                        "field": field,
                        "code": "russian_language_quality",
                        "severity": "review",
                        "excerpt": match.group(0),
                        "reason": (
                            f"В поле «{field}» обнаружена известная грамматическая или "
                            "лексическая ошибка; проверьте управление и сочетаемость слов."
                        ),
                    }
                )
    return issues


def validate_auxiliary_future_promises(fields: dict[str, str]) -> list[dict]:
    """Flag explicit promises in synthesis/advice, where no forecast role can soften them."""
    certainty = re.compile(
        r"\b(?:неизбежно|точно|гарантированно|исполнится|сбудется|станете|станет|"
        r"принес[её]т|ожидается|произойд[её]т|получите|получит|наступит|"
        r"прояснится|откроется|будет\s+раскрыта|будет\s+решена|обещает|"
        r"предвещает|предстоит|потребует|вспыхнет|прид[её]т|оберн[её]тся|"
        r"вырастет|начн[её]т|обеспечит|позволит|откроет)\b",
        re.IGNORECASE,
    )
    qualification = re.compile(
        r"может|возможно|вероятно|скорее|вероятн\w*|возможн\w*|есть\s+риск|"
        r"тенденц\w*|сценар\w*|предполож\w*",
        re.IGNORECASE,
    )
    issues: list[dict] = []
    for field, text in fields.items():
        for sentence in re.split(r"(?<=[.!?])\s+", str(text or "")):
            match = certainty.search(sentence)
            if not match or qualification.search(sentence):
                continue
            issues.append(
                {
                    "field": field,
                    "excerpt": sentence.strip()[:220],
                    "reason": (
                        f"Поле «{field}» обещает будущее как факт. Смягчите формулировку "
                        "или оставьте её как возможный сценарий."
                    ),
                }
            )
            break
    return issues
