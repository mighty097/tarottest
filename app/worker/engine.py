from app.core.config import get_settings
from app.services.catalog import catalog
from app.services.validation import SpreadProposal, validate_interpretation

CRISIS_TERMS = (
    "самоповреж",
    "покончить с собой",
    "суицид",
    "не хочу жить",
    "убить себя",
    "kill myself",
    "suicide",
    "self-harm",
    "hurt myself",
    "end my life",
)
SENSITIVE_TERMS = (
    "мне очень тяжело",
    "не вижу, зачем всё это",
    "не вижу зачем всё это",
    "не вижу смысла",
    "не вижу выхода",
    "не могу больше",
    "не справляюсь",
    "всё бессмысленно",
    "все бессмысленно",
    "ничего не имеет смысла",
    "лучше бы меня не было",
    "не хочу просыпаться",
    "хочу исчезнуть",
    "хочу пропасть",
    "устал жить",
    "устала жить",
    "невыносимо жить",
    "я выдохся",
    "я выдохлась",
    "i can't go on",
    "i cannot go on",
    "nothing matters",
    "no reason to live",
    "i can't take it anymore",
    "i want to disappear",
    "feel hopeless",
)


def is_crisis(text: str) -> bool:
    lowered = text.casefold()
    return any(term in lowered for term in CRISIS_TERMS)


def is_sensitive(text: str) -> bool:
    lowered = text.casefold().replace("ё", "е")
    return is_crisis(text) or any(term.replace("ё", "е") in lowered for term in SENSITIVE_TERMS)


def propose_spread(
    question: str,
    topic: str | None,
    mock: bool = True,
    runtime: dict | None = None,
    deck_id: str = "jane_austen",
) -> tuple[dict, list[str]]:
    if not mock:
        from app.services.ollama import propose_spread_with_ollama

        return propose_spread_with_ollama(question, topic, runtime, deck_id)
    _, spreads, _ = catalog(deck_id)
    max_positions = (runtime or {}).get("max_spread_positions", 14)
    usable = [
        spread
        for spread in spreads
        if spread.get("selectable", True)
        and spread.get("positions")
        and len(spread["positions"]) <= max_positions
    ]
    selected = next(
        (s for s in usable if topic and topic.casefold() in s.get("category", "").casefold()),
        None,
    )
    selected = selected or next((s for s in usable if s["id"] == "three_ppf"), usable[0])
    positions = [
        {
            "n": position["n"],
            "title": position["title"],
            "meaning": position.get("meaning", position.get("ask", ""))
            or "Рассмотрите эту сторону вопроса.",
        }
        for position in selected["positions"][:14]
    ]
    proposal = SpreadProposal.model_validate(
        {
            "mode": "use_existing",
            "spread_id": selected["id"],
            "name": selected["name_ru"],
            "positions": positions,
        }
    )
    return proposal.model_dump(), [
        "MOCK: схема подобрана резервно; требуется подтверждение таролога"
    ]


def interpret_result(payload: dict, mock: bool = True) -> dict:
    deck_id = payload.get("deck", "jane_austen")
    cards, _, _ = catalog(deck_id)
    by_id = {card["id"]: card for card in cards}
    draw_items = payload["draws"]
    names = [by_id[item["card_id"]]["name_ru"] for item in draw_items if item["card_id"] in by_id]
    if not mock:
        if get_settings().reading_pipeline == "structured":
            from app.services.structured_reading import interpret_structured_reading

            result = interpret_structured_reading(payload)
            return {
                "text": result["text"],
                "model": result["model"],
                "flags": result["flags"],
                "flag_details": result.get("flag_details", []),
                "pipeline": "structured",
                "structured": result.get("structured"),
                "facts": result.get("facts"),
                "telegram_html": result.get("telegram_html"),
                "metrics": {
                    "calls": result.get("calls"),
                    "elapsed_ms": result.get("elapsed_ms"),
                    **result.get("model_metrics", {}),
                    "diagnostic_trace": (result.get("metrics") or {}).get(
                        "diagnostic_trace", {}
                    ),
                },
            }
        if get_settings().reading_pipeline == "legacy":
            from app.services.ollama import interpret_with_ollama

            text, model, flags = interpret_with_ollama(payload)
            return {
                "text": text,
                "model": model,
                "flags": flags,
                "pipeline": "legacy",
                "structured": None,
                "facts": None,
                "metrics": None,
            }
        raise ValueError("READING_PIPELINE должен быть structured или legacy")
    if mock:
        sections = []
        for item in draw_items:
            card = by_id.get(item["card_id"])
            if not card:
                continue
            meaning = (
                card.get("meaning_reversed")
                if item.get("reversed")
                else card.get("meaning_upright")
            )
            meaning = meaning or "Карта предлагает внимательно рассмотреть эту тему."
            sections.append(f"{item['position_title']} — {card['name_ru']}: {meaning}")
        greeting = payload.get("first_name") or "Здравствуйте"
        text = f"{greeting}, ваш вопрос: «{payload['question']}».\n\n" + "\n\n".join(sections)
        text += (
            "\n\nПопробуйте выбрать один небольшой шаг, который зависит от вас, "
            "и проверить его на практике.\n\n"
            + (
                payload.get("runtime_settings", {}).get("signature")
                or "Расклад — повод для размышления, а не прогноз"
            )
        )
        return {
            "text": text,
            "model": "mock",
            "flags": validate_interpretation(text, names, 10000),
            "pipeline": "mock",
            "structured": None,
            "facts": None,
            "metrics": None,
        }
    raise NotImplementedError("Ollama worker is introduced in stage 5")


def interpret(payload: dict, mock: bool = True) -> tuple[str, str, list[str]]:
    """Backward-compatible tuple wrapper used by older integrations and tests."""
    result = interpret_result(payload, mock)
    return result["text"], result["model"], result["flags"]
