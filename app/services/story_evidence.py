"""Source-aware story context for narrative tarot decks.

Card-to-scene attribution and facts from the literary work are deliberately
kept separate: a primary text can confirm a plot fact without proving which
illustration the deck creator assigned to a card.
"""

import json
import re
from collections import defaultdict
from urllib.parse import urlparse

from app.services.catalog import deck_directory


def load_story_evidence(deck_id: str = "jane_austen") -> list[dict]:
    """Load optional, curated story facts for a deck; missing file means no layer."""
    path = deck_directory(deck_id) / "story_evidence.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def story_evidence_documents(deck_id: str = "jane_austen") -> list[dict]:
    """Expose story evidence as RAG documents without mixing it into card records."""
    return [
        {
            "id": f"story_{item['id']}",
            "title": f"Сюжетный факт: {item['novel']}",
            "text": (
                f"Роман: {item['novel']}. Персонажи: {', '.join(item.get('characters', []))}. "
                f"Факт: {item['fact_ru']} Интерпретационный контекст: "
                f"{item.get('interpretive_scope_ru', '')}"
            ),
        }
        for item in load_story_evidence(deck_id)
    ]


def build_story_layer(draw_items: list[dict], selected_cards: list[dict], deck_id: str) -> dict:
    """Bind drawn cards to attributed scenes, primary-text facts and novel groups."""
    evidence = load_story_evidence(deck_id)
    drawn_ids = {card["id"] for card in selected_cards}
    evidence_by_card: dict[str, list[dict]] = defaultdict(list)
    shared_facts_by_novel: dict[str, list[dict]] = defaultdict(list)
    for fact in evidence:
        fact_card_ids = set(fact.get("card_ids", []))
        if len(fact_card_ids) == 1:
            evidence_by_card[next(iter(fact_card_ids))].append(fact)
        elif fact_card_ids and fact_card_ids.issubset(drawn_ids):
            shared_facts_by_novel[fact.get("novel", "")].append(fact)

    by_id = {card["id"]: card for card in selected_cards}
    story_cards = []
    novels: dict[str, list[str]] = defaultdict(list)
    warnings: list[str] = []
    for item in draw_items:
        card = by_id.get(item.get("card_id"))
        if not card:
            warnings.append(f"Не найдена карта {item.get('card_id')!r} для сюжетного слоя")
            continue
        attribution = card.get("austen") or {}
        scene = attribution.get("scene")
        novel = attribution.get("novel")
        if scene and novel:
            novels[novel].append(card["id"])
        facts = evidence_by_card.get(card["id"], [])
        if scene and not attribution.get("sources"):
            warnings.append(f"У карточной атрибуции {card['name_ru']} нет ссылки на источник")
        if scene and not facts:
            warnings.append(
                f"Для сцены {card['name_ru']} пока нет отдельного проверенного факта "
                "из первичного текста"
            )
        story_cards.append(
            {
                "card_id": card["id"],
                "card_name": card["name_ru"],
                "position_title": item.get(
                    "position_title", f"Позиция {item.get('position_n', '?')}"
                ),
                "scene": scene,
                "novel": novel,
                "attribution_sources": attribution.get("sources", []),
                "attribution_confidence": attribution.get("confidence"),
                "facts": facts,
            }
        )

    novel_groups = [
        {
            "novel": novel,
            "card_ids": card_ids,
            "facts": shared_facts_by_novel.get(novel, []),
        }
        for novel, card_ids in novels.items()
        if len(card_ids) > 1
    ]
    distinct_novels = list(novels)
    cross_novel_note = None
    if len(distinct_novels) > 1:
        cross_novel_note = (
            "Карты происходят из разных романов. Их можно сопоставлять тематически, "
            "но нельзя представлять как встречу персонажей или общий сюжетный эпизод."
        )
    return {
        "cards": story_cards,
        "novel_groups": novel_groups,
        "cross_novel_note": cross_novel_note,
        "warnings": warnings,
    }


def validate_story_layer(layer: dict, selected_cards: list[dict]) -> list[str]:
    """Deterministically validate evidence IDs, card links, novels and source URLs."""
    flags = list(layer.get("warnings", []))
    drawn = {card["id"]: card for card in selected_cards}
    for entry in layer.get("cards", []):
        card = drawn.get(entry.get("card_id"))
        if not card:
            flags.append(f"Сюжетный слой ссылается на невыпавшую карту {entry.get('card_id')}")
            continue
        if entry.get("novel") != (card.get("austen") or {}).get("novel"):
            flags.append(f"Роман в сюжетном слое не совпадает с cards.jsonl для {card['name_ru']}")
        for fact in entry.get("facts", []):
            if entry["card_id"] not in fact.get("card_ids", []):
                flags.append(f"Факт {fact.get('id')} ошибочно связан с {entry['card_id']}")
            if fact.get("novel") != entry.get("novel"):
                flags.append(f"Факт {fact.get('id')} относится к другому роману")
            sources = fact.get("sources", [])
            if not sources or any(
                urlparse(source.get("url", "")).scheme != "https"
                or not urlparse(source.get("url", "")).netloc
                for source in sources
            ):
                flags.append(f"У факта {fact.get('id')} отсутствует корректный HTTPS-источник")
    for group in layer.get("novel_groups", []):
        for fact in group.get("facts", []):
            if fact.get("novel") != group.get("novel"):
                flags.append(f"Общий факт {fact.get('id')} относится к другому роману")
            if not set(fact.get("card_ids", [])).issubset(set(group.get("card_ids", []))):
                flags.append(f"Общий факт {fact.get('id')} связан с картами вне этой группы")
            sources = fact.get("sources", [])
            if not sources or any(
                urlparse(source.get("url", "")).scheme != "https"
                or not urlparse(source.get("url", "")).netloc
                for source in sources
            ):
                flags.append(
                    f"У общего факта {fact.get('id')} отсутствует корректный HTTPS-источник"
                )
    return list(dict.fromkeys(flags))


def format_story_prompt(layer: dict) -> str:
    """Return factual story evidence for the model, carefully labelled by source role."""
    card_names = {entry["card_id"]: entry["card_name"] for entry in layer.get("cards", [])}
    lines = ["СЮЖЕТНЫЕ МАТЕРИАЛЫ. Не смешивай атрибуцию изображения и доказанный факт романа."]
    for entry in layer.get("cards", []):
        if not entry.get("scene"):
            continue
        lines.append(
            f"{entry['position_title']} / {entry['card_name']}: "
            f"атрибуция сцены в колоде — {entry['scene']} (роман: {entry['novel']}; "
            f"уверенность атрибуции: {entry.get('attribution_confidence') or 'не указана'})."
        )
        if entry.get("attribution_sources"):
            lines.append(
                "Источники именно карточной атрибуции: " + "; ".join(entry["attribution_sources"])
            )
        for fact in entry.get("facts", []):
            lines.append(f"Первичный текст подтверждает: {fact['fact_ru']}")
            lines.append(
                "Только как допустимая область аналогии: " + fact.get("interpretive_scope_ru", "")
            )
            lines.append(
                "Источники первичного текста: "
                + "; ".join(source["url"] for source in fact.get("sources", []))
            )
    for group in layer.get("novel_groups", []):
        lines.append(
            f"Карты {', '.join(group['card_ids'])} происходят из одного романа "
            f"«{group['novel']}». Это общая сюжетная среда; не выдумывай прямое взаимодействие "
            "героев, если его не подтверждают приведённые факты."
        )
        for fact in group.get("facts", []):
            fact_cards = [
                card_names[card_id] for card_id in fact.get("card_ids", []) if card_id in card_names
            ]
            lines.append(
                f"Факт относится именно к картам {', '.join(fact_cards)}: {fact['fact_ru']}"
            )
            lines.append("Граница вывода: " + fact.get("interpretive_scope_ru", ""))
            lines.append(
                "Источник связи: " + "; ".join(source["url"] for source in fact.get("sources", []))
            )
    if layer.get("cross_novel_note"):
        lines.append(layer["cross_novel_note"])
    lines.append(
        "Не пересказывай и не переиначивай сцены в авторском тексте трактовки: сервис добавит "
        "точные карточные атрибуции и подтверждённые факты отдельно. Не добавляй иных событий, "
        "персонажей, мотивов или деталей романов."
    )
    return "\n".join(lines)


def render_story_report(layer: dict) -> str:
    """Render canonical scene attribution and verified plot facts outside model prose."""
    lines = ["**Сюжетный слой колоды — справочные сведения**"]
    for entry in layer.get("cards", []):
        if not entry.get("scene"):
            continue
        lines.append(
            f"- **{entry['position_title']} — {entry['card_name']}:** "
            f"{entry['scene']} («{entry['novel']}»). "
            f"Атрибуция в колоде: {entry.get('attribution_confidence') or 'источник не оценён'}."
        )
        if entry.get("attribution_sources"):
            attribution_links = "; ".join(
                f"[Источник атрибуции {index}]({url})"
                for index, url in enumerate(entry["attribution_sources"], start=1)
            )
            lines.append(f"  Источники атрибуции изображения: {attribution_links}.")
        if entry.get("facts"):
            for fact in entry["facts"]:
                source_links = "; ".join(
                    f"[{source['name']}]({source['url']})" for source in fact.get("sources", [])
                )
                lines.append(f"  Проверка по роману: {fact['fact_ru']} Источник: {source_links}.")
        else:
            lines.append("  Отдельная проверка фактов по первичному тексту пока не добавлена.")
    for group in layer.get("novel_groups", []):
        lines.append(
            f"- **Связь внутри романа:** {', '.join(group['card_ids'])} относятся к "
            f"«{group['novel']}». Общий сюжетный контекст подтверждён; конкретную связь эпизодов "
            "следует ограничивать приведёнными фактами."
        )
        for fact in group.get("facts", []):
            fact_cards = [
                entry["card_name"]
                for entry in layer.get("cards", [])
                if entry["card_id"] in fact.get("card_ids", [])
            ]
            source_links = "; ".join(
                f"[{source['name']}]({source['url']})" for source in fact.get("sources", [])
            )
            lines.append(
                f"  Подтверждённая связь между {', '.join(fact_cards)}: "
                f"{fact['fact_ru']} Источник: {source_links}."
            )
            if fact.get("interpretive_scope_ru"):
                lines.append("  Граница вывода: " + fact["interpretive_scope_ru"])
    if layer.get("cross_novel_note"):
        lines.append("- **Межроманная связь:** " + layer["cross_novel_note"])
    return "\n".join(lines)


def validate_story_draft(draft: str, layer: dict) -> list[str]:
    """Keep model prose clear of plot narration; the app renders sourced facts itself."""
    names: set[str] = set()
    novels: set[str] = set()
    for entry in layer.get("cards", []):
        if entry.get("novel"):
            novels.add(entry["novel"])
        for fact in entry.get("facts", []):
            names.update(fact.get("characters", []))
            names.update(fact.get("aliases", []))
    for group in layer.get("novel_groups", []):
        if group.get("novel"):
            novels.add(group["novel"])
        for fact in group.get("facts", []):
            names.update(fact.get("characters", []))
            names.update(fact.get("aliases", []))

    flags = []
    for name in sorted(names, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", draft, flags=re.IGNORECASE):
            flags.append(
                f"В авторском тексте модели упомянут персонаж {name}; "
                "сюжетные персонажи и факты добавляются отдельным проверенным блоком."
            )
    for novel in sorted(novels, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(novel)}(?!\w)", draft, flags=re.IGNORECASE):
            flags.append(
                f"В авторском тексте модели упомянут роман «{novel}»; "
                "название и сюжетная связь добавляются отдельным проверенным блоком."
            )
    return flags
