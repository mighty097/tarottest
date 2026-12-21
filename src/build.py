# -*- coding: utf-8 -*-
"""Сборка датасета «Таро Джейн Остин» + расклады.

Запуск:  python build.py <папка_вывода>
Читает data_major.py, data_minor.py, data_spreads.py (лежат рядом) и пишет:
  cards.jsonl            — 78 карт, структурированные записи
  spreads.jsonl          — расклады
  knowledge_base.jsonl   — готовые текстовые документы для RAG (карты, расклады, правила)
  deck_info.json         — сведения о колоде и источники
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_major import MAJORS  # noqa: E402
from data_minor import (SUITS, RANK_RU, RANK_EN, SUIT_GEN, SUIT_PLAYING_GEN, PIPS, COURTS, COURT_RU, COURT_EN,  # noqa: E402
                        COURT_RWS, COURT_THOTH, COURT_MARSEILLE, COURT_PLAYING, COURT_NOTES, AUSTEN_PIPS, GD, THOTH)
from data_spreads import SPREADS  # noqa: E402

DECK = "Tarot of Jane Austen (Таро Джейн Остин)"

SRC = {
    "tarotman": "https://tarotman.ru/kolodyi/taro-dzheyn-ostin.html",
    "tarotmuse": "https://www.tarotmuse.com/articlejane.html",
    "llewellyn": "https://llewellyn.com/encyclopedia/article/24387",
    "tarotforum": "https://www.thetarotforum.com/gallery/image/569-jane-austen-tarot/",
    "aeclectic": "https://aeclectic.net/tarot/cards/jane-austen/",
    "tabi": "https://tabi.org.uk/2026/03/deck-review-jane-austen-tarot/",
}

SUIT_RWS_GEN = {"candles": "Жезлов", "teacups": "Кубков", "quills": "Мечей", "coins": "Пентаклей"}
SUIT_ALT_GEN = {"candles": ["Жезлов", "Свечей"], "teacups": ["Кубков", "Чашек"], "quills": ["Мечей"], "coins": ["Пентаклей", "Денариев", "Дисков"]}
COURT_RWS_RU = {"maiden": "Паж", "knight": "Рыцарь", "lady": "Королева", "lord": "Король"}
TONE = {
    "candles": {1: "+", 2: "~", 3: "+", 4: "+", 5: "-", 6: "+", 7: "~", 8: "+", 9: "~", 10: "-"},
    "teacups": {1: "+", 2: "+", 3: "+", 4: "~", 5: "-", 6: "+", 7: "~", 8: "~", 9: "+", 10: "+"},
    "quills": {1: "+", 2: "~", 3: "-", 4: "~", 5: "-", 6: "+", 7: "~", 8: "-", 9: "-", 10: "-"},
    "coins": {1: "+", 2: "~", 3: "+", 4: "~", 5: "-", 6: "+", 7: "~", 8: "+", 9: "+", 10: "+"},
}
TONE_RU = {"+": "поддерживающая", "~": "нейтральная, зависит от контекста", "-": "предупреждающая, трудная"}
YESNO_RU = {"yes": "скорее да, ответ сильный", "likely_yes": "скорее да", "maybe": "зависит от условий", "likely_no": "скорее нет", "no": "нет, ответ сильный"}


def conf(srcs):
    return "высокая (2+ источника)" if len(srcs) >= 2 else "средняя (1 источник)"


def build_cards():
    cards = []
    # --- Старшие арканы
    for m in MAJORS:
        a = m["austen"]
        notes = None
        if m["slug"] == "tower":
            notes = "tarotman.ru ошибочно относит сцену к «Разуму и чувствам»; Луиза Масгроув — героиня «Доводов рассудка» (Tarot Muse)."
        if m["slug"] == "world":
            notes = "tarotman.ru называет жениха Джоном Найтли; в романе и в Tarot Muse это Джордж Найтли."
        cards.append(dict(
            id=f"maj_{m['n']:02d}_{m['slug']}", deck=DECK, arcana="major", number=m["n"], suit=None, rank=None,
            name_ru=m["ru"], name_en=m["en"], aliases_ru=m["alt"],
            analogs=dict(rws=m["en"].split(" (")[0], marseille=m["marseille"], thoth=m["thoth"], playing_card=None),
            correspondences=dict(element=m["element"], planet=m["planet"], zodiac=m["zodiac"], hebrew_letter=m["heb"]),
            keywords_upright=m["kw_up"], keywords_reversed=m["kw_rev"],
            meaning_upright=m["upright"], meaning_reversed=m["reversed"],
            love=m["love"], work=m["work"], advice=m["advice"], yes_no=m["yes_no"],
            tone=None,
            austen=dict(scene=a["scene"], novel=a["novel"], sources=[SRC[s] for s in a["src"]],
                        confidence=conf(a["src"]), interpretation_hook=a["hook"], notes=notes),
        ))
    # --- Числовые карты
    for suit, s in SUITS.items():
        for r in range(1, 11):
            ku, kr, up, rev = PIPS[suit][r]
            sc = AUSTEN_PIPS.get((suit, r))
            austen = None
            if sc:
                austen = dict(scene=sc[0], novel=sc[1], sources=[SRC[x] for x in sc[2]], confidence=conf(sc[2]), interpretation_hook=None, notes=None)
            thoth_name = THOTH[suit][r]
            cards.append(dict(
                id=f"{suit}_{r:02d}", deck=DECK, arcana="minor", number=r, suit=suit, rank=str(r),
                name_ru=f"{RANK_RU[r]} {SUIT_GEN[suit]}", name_en=f"{RANK_EN[r]} of {s['deck_name']}",
                aliases_ru=[f"{RANK_RU[r]} {g}" for g in SUIT_ALT_GEN[suit]],
                analogs=dict(rws=f"{RANK_EN[r]} of {s['rws']}", marseille=f"{r if r > 1 else 'As'} de {s['marseille']}",
                             thoth=f"{RANK_EN[r]} of {s['thoth']} — {thoth_name}", playing_card=f"{RANK_RU[r]} {SUIT_PLAYING_GEN[suit]} {s['playing_sign']}"),
                correspondences=dict(element=s["element"], planet=None, zodiac=GD[suit].get(r) if r > 1 else None, hebrew_letter=None),
                keywords_upright=ku, keywords_reversed=kr, meaning_upright=up, meaning_reversed=rev,
                love=None, work=None, advice=None, yes_no=None, tone=TONE_RU[TONE[suit][r]],
                austen=austen,
            ))
        # --- Придворные
        for c in ("maiden", "knight", "lady", "lord"):
            ch, novel, ku, kr, up, rev = COURTS[suit][c]
            note = COURT_NOTES.get((suit, c))
            src = ["tarotmuse"] + (["tarotforum"] if (suit, c) in {("candles", "maiden"), ("candles", "lady"), ("candles", "lord")} else []) + (["tarotman"] if True else [])
            cards.append(dict(
                id=f"{suit}_{c}", deck=DECK, arcana="minor", number=None, suit=suit, rank=c,
                name_ru=f"{COURT_RU[c]} {SUIT_GEN[suit]}", name_en=f"{COURT_EN[c]} of {s['deck_name']}",
                aliases_ru=[f"{COURT_RWS_RU[c]} {SUIT_RWS_GEN[suit]}"],
                analogs=dict(rws=f"{COURT_RWS[c]} of {s['rws']}", marseille=f"{COURT_MARSEILLE[c]} de {s['marseille']}",
                             thoth=f"{COURT_THOTH[c]} of {s['thoth']}", playing_card=(f"{COURT_PLAYING[c]} {SUIT_PLAYING_GEN[suit]} {s['playing_sign']}" if COURT_PLAYING[c] else "нет аналога в колоде из 52 карт")),
                correspondences=dict(element=s["element"], planet=None, zodiac=None, hebrew_letter=None),
                keywords_upright=ku, keywords_reversed=kr, meaning_upright=up, meaning_reversed=rev,
                love=None, work=None, advice=None, yes_no=None, tone="персонаж (человек или роль)",
                austen=dict(scene=f"персонаж: {ch}", novel=novel, sources=[SRC[x] for x in src], confidence="высокая (2+ источника)" if len(src) >= 2 else "средняя (1 источник)",
                            interpretation_hook=None,
                            notes=(note or None)),
            ))
    return cards


def card_text(c):
    lines = []
    head = f"Карта: {c['name_ru']} ({c['name_en']})."
    if c["arcana"] == "major":
        head += f" Старший аркан № {c['number']}."
    elif c["rank"] in ("maiden", "knight", "lady", "lord"):
        head += " Придворная карта."
    else:
        head += f" Младший аркан, числовая карта ({c['number']})."
    lines.append(head + " Колода: Таро Джейн Остин (Diane Wilkes, Lola Airaghi).")
    an = c["analogs"]
    lines.append(f"Аналоги в других колодах. Райдер-Уэйт: {an['rws']}. Марсельское Таро: {an['marseille']}. Таро Тота: {an['thoth']}."
                 + (f" Игральные карты: {an['playing_card']}." if an.get("playing_card") else ""))
    if c["aliases_ru"]:
        lines.append("Другие русские названия: " + ", ".join(c["aliases_ru"]) + ".")
    co = c["correspondences"]
    corr = []
    if co.get("element"):
        corr.append(f"стихия: {co['element']}")
    if co.get("planet"):
        corr.append(f"планета: {co['planet']}")
    if co.get("zodiac"):
        corr.append(f"знак/декада: {co['zodiac']}")
    if co.get("hebrew_letter"):
        corr.append(f"буква: {co['hebrew_letter']}")
    if corr:
        lines.append("Соответствия: " + "; ".join(corr) + ".")
    a = c.get("austen")
    if a:
        lines.append(f"Сцена в колоде: {a['scene']} (роман: {a['novel']}). Достоверность: {a['confidence']}."
                     + (f" Образ для толкования: {a['interpretation_hook']}" if a.get("interpretation_hook") else "")
                     + (f" Примечание: {a['notes']}" if a.get("notes") else ""))
    else:
        lines.append("Сцена в колоде: подтверждённого описания нет; опирайтесь на значение карты и не выдумывайте сюжет.")
    lines.append("Ключевые слова (прямое положение): " + ", ".join(c["keywords_upright"]) + ".")
    lines.append("Значение (прямое): " + c["meaning_upright"])
    lines.append("Ключевые слова (перевёрнутое положение, по запросу): " + ", ".join(c["keywords_reversed"]) + ".")
    lines.append("Значение (перевёрнутое): " + c["meaning_reversed"])
    if c.get("love"):
        lines.append("В отношениях: " + c["love"])
    if c.get("work"):
        lines.append("В работе и деньгах: " + c["work"])
    if c.get("advice"):
        lines.append("Совет: " + c["advice"])
    if c.get("yes_no"):
        lines.append("Да/нет: " + YESNO_RU[c["yes_no"]] + ".")
    if c.get("tone") and c["arcana"] == "minor":
        lines.append("Тон карты: " + c["tone"] + ".")
    return "\n".join(lines)


def spread_text(s):
    lines = [f"Расклад: {s['name_ru']} ({s['name_en']}). Карт: {s['cards']}. Тема: {s['category']}. Сложность: {s['difficulty']} из 3.",
             f"Когда использовать: {s['when']}",
             f"Схема: {s['layout']}"]
    for p in s["positions"]:
        ask = f" Вопрос к позиции: {p['ask']}" if p.get("ask") else ""
        lines.append(f"Позиция {p['n']} — {p['title']}: {p['meaning']}{ask}")
    for t in s["tips"]:
        lines.append("Подсказка: " + t)
    lines.append("Происхождение: " + s["origin"] + ".")
    return "\n".join(lines)


RULES = [
 dict(id="rule_deck_overview", title="О колоде Таро Джейн Остин", text=(
  "Таро Джейн Остин (Tarot of Jane Austen, Jane Austen Tarot): автор колоды Diane Wilkes, художница Lola Airaghi, издательство Lo Scarabeo (2006), "
  "в США колоду выпустило Llewellyn (2007), переиздание к 250-летию Остин вышло в 2026 году с некоторыми изменениями. В колоде 78 карт: 22 Старших и 56 Младших арканов. "
  "Структура и толкования основаны на системе Райдера-Уэйта-Смит: Шут = 0, Сила = VIII, Справедливость = XI. Названия Старших арканов традиционные. "
  "Масти переименованы: Подсвечники (Жезлы), Чайные чашки (Кубки), Перья (Мечи), Монеты (Пентакли). Придворные карты: Дева (Паж), Рыцарь, Леди (Королева), Лорд (Король). "
  "Каждая карта показывает сцену или персонажа из романов Остин: «Гордость и предубеждение», «Эмма», «Разум и чувства», «Мэнсфилд-парк», «Нортенгерское аббатство», «Доводы рассудка» и «Леди Сьюзен». "
  "Единственное исключение: Верховная Жрица изображает саму Джейн Остин. Главная идея колоды (по предисловию Уилкс): и Таро, и романы Остин говорят о важности баланса в жизни. "
  "Самая сильная тема колоды — отношения, любовь, чувства и разум, хотя читать можно любые вопросы. Главные источники: tarotman.ru, Tarot Muse, Llewellyn, The Tarot Forum.")),
 dict(id="rule_suits", title="Масти колоды и их значение", text=(
  "Подсвечники (Candles, аналог Жезлов, Трефы): огонь, энергия, воля, страсть, инициатива, карьерный и творческий порыв; знаки Овен, Лев, Стрелец. "
  "Чайные чашки (Teacups, аналог Кубков, Червы): вода, чувства, любовь, отношения, интуиция; знаки Рак, Скорпион, Рыбы. "
  "Перья (Quills, аналог Мечей, Пики): воздух, мысль, речь, письма, решения, конфликты, истина; знаки Близнецы, Весы, Водолей. "
  "Монеты (Coins, аналог Пентаклей, Бубны): земля, деньги, труд, дом, быт, здоровье и материальная устойчивость; знаки Телец, Дева, Козерог. "
  "Логика переименования: в романах Остин много чая, писем, написанных пером при свечах, и разговоров о деньгах, которые определяют судьбу героев.")),
 dict(id="rule_court_cards", title="Придворные карты: кто есть кто", text=(
  "Придворные карты в этой колоде изображают конкретных героев романов; в раскладе их можно читать как людей, роли или модели поведения. "
  "Подсвечники: Дева — Лидия Беннет, Рыцарь — Генри Тилни, Леди — Элизабет Беннет, Лорд — капитан Уэнтуорт. "
  "Чайные чашки: Дева — Марианна Дэшвуд, Рыцарь — Джон Уиллоуби, Леди — Джейн Беннет, Лорд — Чарльз Бингли. "
  "Перья: Дева — Эмма Вудхаус, Рыцарь — Фрэнк Черчилль, Леди — Энн Эллиот, Лорд — Фицуильям Дарси. "
  "Монеты: Дева — Шарлотта Лукас, Рыцарь — Эдвард Феррарс, Леди — Элинор Дэшвуд, Лорд — полковник Брэндон. "
  "Соответствие рангам в других колодах: Дева = Паж (в Таро Тота Принцесса), Рыцарь = Рыцарь (Принц), Леди = Королева (Королева), Лорд = Король (Рыцарь). "
  "В колоде из 52 игральных карт у Рыцаря аналога нет. Уилкс подбирала персонажей по архетипу масти, а не по тому, к какой книге они относятся.")),
 dict(id="rule_major_path", title="Старшие арканы как путь и сюжетная цепочка «Эммы»", text=(
  "Старшие арканы читаются как путь Шута от начала (0) до завершения (XXI, Мир). Условно: I–VII — становление личности, VIII–XIV — зрелость и самореализация, XV–XXI — кризис, очищение и итог. "
  "Выпавший Старший аркан указывает на значимую, часто судьбоносную тему; много Старших арканов в раскладе означает, что события во многом определяются обстоятельствами, а не повседневными решениями. "
  "В этой колоде пять последних карт сильно связаны с «Эммой»: Умеренность (Эмма и Джейн Фэрфакс), Луна (тёмная ночь души Эммы), Солнце (помолвка с Найтли), Суд (последнее препятствие к браку), Мир (свадьба). "
  "Если несколько из этих карт выпали вместе, читайте их как этапы одной истории о взрослении и обретении союза.")),
 dict(id="rule_numbers", title="Числовые значения младших арканов", text=(
  "Туз — начало, семя возможности. Двойка — выбор, пара, баланс. Тройка — рост, развитие, первые результаты. Четвёрка — стабильность, структура, пауза. "
  "Пятёрка — конфликт, кризис, испытание. Шестёрка — гармония, переход, восстановление. Семёрка — проверка, оценка, оборона или иллюзии. "
  "Восьмёрка — движение, труд, мастерство или ограничение. Девятка — почти завершение, итог усилий. Десятка — завершение цикла, предел, иногда избыток. "
  "Если в раскладе три и более карт с одним номером, этот мотив усиливается: несколько двоек говорят о выборе без окончательного решения, несколько четвёрок — о стабилизации и временной паузе, несколько пятёрок — о конфликте.")),
 dict(id="rule_dominance", title="Преобладание мастей и Старших арканов", text=(
  "Посчитайте масти: если преобладает одна, ситуация сосредоточена в её сфере (Подсвечники — действие, Чашки — чувства, Перья — мысли и слова, Монеты — ресурсы и быт). "
  "Если масть отсутствует, соответствующая сторона жизни в ситуации не затронута или недооценена. "
  "Баланс мастей означает, что ситуация многогранна. Несколько Старших арканов подчёркивают серьёзность темы. Много придворных карт говорит о том, что в ситуации важны люди и их позиции.")),
 dict(id="rule_reversals", title="Перевёрнутые карты: как поступать", text=(
  "В этой колоде перевёрнутое положение не принято: автор обзора на tarotman.ru считает, что значения полноценны и без переворота, а у каждого персонажа и так есть теневая сторона, о которой знает читавший роман. "
  "В переиздании 2026 года рубашка карт не симметрична, то есть колода для прямого чтения. По умолчанию читайте только прямые значения; перевёрнутые значения в данных приведены на случай, если пользователь сам просит их использовать. "
  "Тёмную сторону карты в прямом положении можно раскрыть через слабости героя на картинке.")),
 dict(id="rule_reading_algorithm", title="Алгоритм трактовки расклада для ассистента", text=(
  "1) Уточни вопрос; размытый вопрос переформулируй в «как», «на что опереться», «что важно заметить». "
  "2) Определи расклад и позиции; если расклад не назван, предложи подходящий из базы по теме вопроса. "
  "3) Для каждой карты назови позицию, карту и (если она есть в данных) сцену из романа Остин, затем дай смысл карты именно в этой позиции. "
  "4) Не выдумывай сцены: если для карты нет подтверждённой сцены, опирайся на значение. "
  "5) Оцени общий фон: преобладающая масть, количество Старших арканов, повторяющиеся числа, придворные карты как люди. "
  "6) Найди связи: пары позиций, цепочку «Эммы», карты из одного романа (как герои взаимодействовали между собой). "
  "7) В итоге дай краткий вывод в три-пять предложений и практический совет. Формулировки вероятностные: «скорее», «может указывать». "
  "8) Не давай категоричных прогнозов о здоровье, смерти, суде, деньгах и чужих намерениях; такие вопросы рассматривай как размышление о состоянии и вариантах. "
  "9) Если за вопросом слышится кризис (самоповреждение, насилие, острое отчаяние), выйди из режима гадания, ответь поддерживающе и предложи обратиться к близким или специалистам.")),
 dict(id="rule_combos", title="Правила сочетаний карт", text=(
  "Читайте карты в связке, как предложение: соседние карты уточняют друг друга. Поддерживающая карта рядом с предупреждающей смягчает её, две предупреждающих подряд усиливают тревожный сигнал. "
  "Придворная карта рядом с числовой часто означает, что событие связано с этим человеком. Старший аркан рядом с младшим показывает, что бытовое событие имеет глубокий смысл. "
  "Для колоды Остин: если рядом две карты из одного романа, подумайте, как эти герои влияли друг на друга, и вплетите это в чтение. Например, Двойка Монет (Уиллоуби и мисс Грей) рядом с Дьяволом (леди Сьюзен) может говорить о расчёте и манипуляции в отношениях.")),
 dict(id="rule_data_notes", title="Примечания к данным и расхождения источников", text=(
  "Сцены Старших арканов и придворных карт подтверждены статьёй Tarot Muse (Carolyn Guss) и частично другими источниками. Подтверждены сцены лишь у семи из сорока числовых карт: "
  "Двойка Подсвечников, Тройка Подсвечников, Двойка Чашек, Тройка Чашек, Тройка Перьев, Двойка Монет, Четвёрка Монет. Для остальных числовых карт сцена не указана, потому что подтверждения нет; значения даны по общей традиции Райдера-Уэйта. "
  "Расхождения: tarotman.ru относит сцену Башни к «Разуму и чувствам», тогда как Луиза Масгроув — героиня «Доводов рассудка»; в Мире жених назван Джоном Найтли, на самом деле Джорджем. "
  "tarotman.ru называет Леди «Джулия Беннет», что похоже на ошибку (в Tarot Muse это Джейн Беннет). По tarotman.ru на карте Девы Подсвечников также изображена Китти, а на Рыцаре Подсвечников — Кэтрин рядом с Генри Тилни. "
  "Книга Дайан Уилкс (толкования каждой карты, раздел «What would Jane do?», четыре расклада) не входит в датасет; значения карт написаны автором датасета самостоятельно.")),
]


def main(out):
    os.makedirs(out, exist_ok=True)
    cards = build_cards()
    assert len(cards) == 78, len(cards)
    assert len({c["id"] for c in cards}) == 78
    assert sum(1 for c in cards if c["arcana"] == "major") == 22
    assert sum(1 for c in cards if c["arcana"] == "minor") == 56
    with open(os.path.join(out, "cards.jsonl"), "w", encoding="utf-8") as f:
        for c in cards:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "spreads.jsonl"), "w", encoding="utf-8") as f:
        for s in SPREADS:
            assert s["cards"] == len(s["positions"]) or s["id"] == "austen_card_connections", s["id"]
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    docs = []
    for r in RULES:
        docs.append(dict(id=r["id"], type="rule", title=r["title"], text=r["title"] + ".\n" + r["text"], meta={}))
    for c in cards:
        docs.append(dict(id=c["id"], type="card", title=c["name_ru"], text=card_text(c),
                         meta=dict(arcana=c["arcana"], suit=c["suit"], name_en=c["name_en"], number=c["number"])))
    for s in SPREADS:
        docs.append(dict(id="spread_" + s["id"], type="spread", title=s["name_ru"], text=spread_text(s),
                         meta=dict(cards=s["cards"], category=s["category"])))
    with open(os.path.join(out, "knowledge_base.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    info = dict(deck=DECK, cards=78, major=22, minor=56, spreads=len(SPREADS), rules=len(RULES), documents=len(docs),
                verified_scenes=dict(major=22, court=16, pips=len(AUSTEN_PIPS), pips_total=40), sources=SRC)
    with open(os.path.join(out, "deck_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("OK:", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
