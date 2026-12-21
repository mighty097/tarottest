import re
import unicodedata

from app.services.catalog import catalog


def normalize_card_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    return " ".join(re.sub(r"[^\w]+", " ", normalized).split())


def find_card(name: str, deck_id: str = "jane_austen") -> dict | None:
    cards, _, _ = catalog(deck_id)
    wanted = normalize_card_name(name)
    for card in cards:
        names = [card["id"], card["name_ru"], card["name_en"], *card.get("aliases_ru", [])]
        if any(normalize_card_name(candidate) == wanted for candidate in names):
            return card
    return None
