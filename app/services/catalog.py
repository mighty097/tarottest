import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
DECK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def deck_directory(deck_id: str = "jane_austen") -> Path:
    if not DECK_ID_RE.fullmatch(deck_id):
        raise ValueError("Некорректный идентификатор колоды")
    directory = DATA if deck_id == "jane_austen" else DATA / "decks" / deck_id
    if not directory.is_dir():
        raise FileNotFoundError(f"Колода не найдена: {deck_id}")
    return directory


def load_jsonl(name: str, deck_id: str = "jane_austen") -> list[dict]:
    path = deck_directory(deck_id) / name
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def catalog(deck_id: str = "jane_austen") -> tuple[list[dict], list[dict], dict[str, dict]]:
    cards = load_jsonl("cards.jsonl", deck_id)
    spreads = load_jsonl("spreads.jsonl", deck_id)
    knowledge = {item["id"]: item for item in load_jsonl("knowledge_base.jsonl", deck_id)}
    return cards, spreads, knowledge


def available_decks() -> list[dict[str, str]]:
    candidates = [("jane_austen", DATA)]
    deck_root = DATA / "decks"
    if deck_root.exists():
        candidates.extend(
            (folder.name, folder)
            for folder in deck_root.iterdir()
            if folder.is_dir() and DECK_ID_RE.fullmatch(folder.name)
        )
    result = []
    for deck_id, folder in candidates:
        info_path = folder / "deck_info.json"
        name = deck_id
        if info_path.exists():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            name = info.get("deck", deck_id)
        if all(
            (folder / filename).is_file()
            for filename in ("cards.jsonl", "spreads.jsonl", "knowledge_base.jsonl")
        ):
            result.append({"id": deck_id, "name": name})
    return result
