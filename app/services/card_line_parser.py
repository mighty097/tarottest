from __future__ import annotations

import re
import unicodedata


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def parse_card_line(line: str, cards: list[dict], expected_positions: int) -> dict:
    """Resolve comma/semicolon/newline-separated card names and orientation marks."""
    aliases: dict[str, list[dict]] = {}
    for card in cards:
        aliases_for_card = [card.get("name_ru"), card.get("name_en")]
        aliases_for_card.extend(card.get("aliases_ru") or [])
        aliases_for_card.extend(card.get("aliases_en") or [])
        for name in aliases_for_card:
            if not isinstance(name, str) or not name.strip():
                continue
            key = _normalize(name)
            aliases.setdefault(key, [])
            if all(item["id"] != card["id"] for item in aliases[key]):
                aliases[key].append(card)

    items = [item.strip() for item in re.split(r"[,;\n]+", line) if item.strip()]
    draws = []
    errors = []
    if len(items) != expected_positions:
        errors.append(f"Ожидалось {expected_positions} карт, в строке найдено {len(items)}.")

    used_ids: set[str] = set()
    for index, raw in enumerate(items, start=1):
        value = raw.strip().rstrip(".… ")
        reversed_card = False
        marker = re.search(r"(?:\s*\(\s*п\s*\)|\s+п|\s*↓)\s*$", value, re.IGNORECASE)
        if marker:
            reversed_card = True
            value = value[: marker.start()].strip()
        matches = aliases.get(_normalize(value), [])
        if not matches:
            errors.append(f"Позиция {index}: не удалось распознать «{raw}».")
            continue
        if len(matches) > 1:
            display_names = ", ".join(item["name_ru"] for item in matches)
            errors.append(f"Позиция {index}: название «{raw}» неоднозначно ({display_names}).")
            continue
        card = matches[0]
        if card["id"] in used_ids:
            errors.append(f"Позиция {index}: карта «{card['name_ru']}» уже использована.")
            continue
        used_ids.add(card["id"])
        draws.append(
            {
                "position_n": index,
                "card_id": card["id"],
                "card_name": card["name_ru"],
                "reversed": reversed_card,
            }
        )
    return {"draws": draws, "errors": errors, "expected_positions": expected_positions}
