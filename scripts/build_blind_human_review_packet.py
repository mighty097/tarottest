"""Build a blind A/B human-review packet from the fixed 25-scenario runs."""

from __future__ import annotations

import json
import random
from pathlib import Path

from app.services.catalog import catalog
from app.services.structured_reading import build_reading_facts, resolve_spread_positions

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "benchmarks" / "structured_quality_runs_2026-12-21.jsonl"
CANDIDATE = ROOT / "benchmarks" / "structured_quality_runs_2026-12-22_v2.jsonl"
PACKET = ROOT / "benchmarks" / "blind_human_review_2026-12-22.md"
KEY = ROOT / "benchmarks" / "blind_human_review_key_2026-12-22.json"
SEED = 20261222


def load(path: Path) -> dict[str, dict]:
    return {
        item["scenario_id"]: item
        for item in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
        if item.get("scenario_id")
    }


def main() -> None:
    baseline = load(BASELINE)
    candidate = load(CANDIDATE)
    if set(baseline) != set(candidate) or len(baseline) != 25:
        raise SystemExit("Ожидаются ровно 25 одинаковых завершённых сценариев в обеих версиях")
    cards, _, _ = catalog("jane_austen")
    cards_by_id = {card["id"]: card for card in cards}
    rng = random.Random(SEED)
    packet = [
        "# Слепая оценка A/B: трактовки Таро",
        "",
        "**Инструкция рецензенту:** версии A и B перемешаны. Не пытайтесь угадать модель или дату. "
        "Оценивайте качество текста относительно вопроса, роли позиции и справочных значений. "
        "Не смотрите автоматические флаги; их нет в этом документе.",
        "",
        "Для каждой версии поставьте оценки 1–5 по пяти критериям: значение карты, роль позиции, "
        "связь с вопросом, обоснованность, естественность русского текста. Критические и "
        "существенные ошибки цитируйте дословно и объясняйте.",
        "",
    ]
    key: dict[str, dict] = {}
    for index, scenario_id in enumerate(sorted(baseline), start=1):
        old = baseline[scenario_id]
        new = candidate[scenario_id]
        if old.get("error") or new.get("error"):
            raise SystemExit(f"Сценарий {scenario_id} содержит runtime error")
        if old["question"] != new["question"] or old["draws"] != new["draws"]:
            raise SystemExit(f"Сценарий {scenario_id}: вопрос/карты отличаются")
        new_is_a = bool(rng.getrandbits(1))
        version_a, version_b = (new, old) if new_is_a else (old, new)
        key[scenario_id] = {
            "A": "candidate" if new_is_a else "baseline",
            "B": "baseline" if new_is_a else "candidate",
        }
        facts = build_reading_facts(
            old["draws"],
            positions=resolve_spread_positions(old["spread_id"], "jane_austen"),
            spread_id=old["spread_id"],
        )
        packet.extend(
            [
                f"## Сценарий {index:02d}",
                "",
                f"**Вопрос:** {old['question']}",
                f"**Схема:** {facts.get('spread_title', old['spread_id'])}",
                "",
                "### Карты и справочные значения",
                "",
            ]
        )
        for position in facts["positions"]:
            card = cards_by_id[position["card_id"]]
            orientation = "перевёрнутая" if position["orientation"] == "reversed" else "прямая"
            packet.extend(
                [
                    f"{position['position_n']}. **{position['position_title']}** — "
                    f"{card['name_ru']} ({orientation})",
                    f"   - Значение: {position['meaning']}",
                    f"   - Фокус позиции: {position['position_focus']}",
                ]
            )
        packet.extend(
            [
                "",
                "### Версия A",
                "",
                version_a["text"],
                "",
                "### Версия B",
                "",
                version_b["text"],
                "",
                "### Оценка рецензента",
                "",
                "| Критерий | A (1–5) | B (1–5) |",
                "|---|---:|---:|",
                "| Центральное значение карты и ориентация | | |",
                "| Прямой ответ на роль позиции | | |",
                "| Связь с вопросом пользователя | | |",
                "| Обоснованность, без выдуманных причин/фактов | | |",
                "| Естественность и связность текста | | |",
                "| Синтез и совет в целом | | |",
                "",
                "**Критические/существенные ошибки (версия, точная цитата, объяснение, опора):**",
                "",
                "**Предпочтение:** A / B / равны. Почему: ",
                "",
                "---",
                "",
            ]
        )
    PACKET.write_text("\n".join(packet), encoding="utf-8")
    KEY.write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Created {PACKET.relative_to(ROOT)}")
    print(f"Created blind key {KEY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
