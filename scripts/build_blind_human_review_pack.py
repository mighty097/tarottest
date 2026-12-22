"""Build blinded A/B packs for independent human review of synthetic readings."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from app.services.structured_reading import build_reading_facts, resolve_spread_positions

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "benchmarks" / "structured_quality_runs_2026-12-21.jsonl"
CURRENT = ROOT / "benchmarks" / "structured_quality_runs_2026-12-22_v20.jsonl"
OUTPUT = ROOT / "benchmarks" / "human_review_v20"


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    return {
        item["scenario_id"]: item
        for item in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
        if item.get("scenario_id")
    }


def render_reading(record: dict[str, Any], facts: dict[str, Any]) -> str:
    positions = record["structured"]["positions"]
    by_id = {item["position_id"]: item for item in facts["positions"]}
    lines: list[str] = []
    for item in positions:
        fact = by_id[item["position_id"]]
        orientation = "перевёрнутая" if item["orientation"] == "reversed" else "прямая"
        lines.extend(
            [
                f"**{fact['position_title']} — {fact['card_name']} ({orientation})**",
                f"Проверенное значение: {fact['meaning']}",
                f"Трактовка: {item['interpretation']}",
                "",
            ]
        )
    lines.extend(
        [
            f"**Общий вывод:** {record['structured']['synthesis']}",
            "",
            f"**Практический ориентир:** {record['structured']['advice']}",
        ]
    )
    return "\n".join(lines)


def build_reviewer_pack(
    reviewer: int,
    baseline: dict[str, dict[str, Any]],
    current: dict[str, dict[str, Any]],
    scenario_ids: list[str],
) -> tuple[str, dict[str, Any]]:
    rng = random.Random(20261222 + reviewer)
    shuffled = list(scenario_ids)
    rng.shuffle(shuffled)
    lines = [
        f"# Слепая независимая оценка трактовок — рецензент {reviewer}",
        "",
        "В каждом кейсе представлены две версии одного расклада: A и B. Какая из них новее, "
        "не сообщается. Оценивайте только содержание, не пытайтесь угадать версию.",
        "",
        "## Шкала",
        "Оцените каждую версию по пяти критериям от 1 до 5 (5 — лучше):",
        "1. **Точность карты:** смысл и ориентация карты переданы верно.",
        "2. **Соответствие позиции:** текст отвечает именно на вопрос позиции.",
        "3. **Связь с вопросом:** трактовка относится к заданной сфере и вопросу.",
        "4. **Обоснованность:** нет выдуманных причин, мотивов, событий и уверенных прогнозов.",
        "5. **Ясность:** естественный русский язык, понятная и не повторяющаяся мысль.",
        "",
        "Для каждой версии отметьте серьёзную ошибку, если она есть, и приведите точную цитату. "
        "В конце кейса выберите A, B или равенство. Оценивайте версии независимо; не обсуждайте "
        "ответы с другим рецензентом до завершения обеих форм.",
        "",
        "---",
        "",
    ]
    key: dict[str, Any] = {"reviewer": reviewer, "cases": {}}
    for index, scenario_id in enumerate(shuffled, start=1):
        old = baseline[scenario_id]
        new = current[scenario_id]
        if old.get("error") or new.get("error"):
            raise RuntimeError(f"Сценарий {scenario_id} содержит ошибку генерации")
        if old["draws"] != new["draws"]:
            raise RuntimeError(f"Набор карт отличается для {scenario_id}")
        positions = resolve_spread_positions(old["spread_id"], "jane_austen")
        facts = build_reading_facts(
            old["draws"], "jane_austen", positions, spread_id=old["spread_id"]
        )
        a_is_current = bool(rng.getrandbits(1))
        version_a = new if a_is_current else old
        version_b = old if a_is_current else new
        key["cases"][f"case_{index:02d}"] = {
            "scenario_id": scenario_id,
            "A": "current_v20" if a_is_current else "baseline",
            "B": "baseline" if a_is_current else "current_v20",
        }
        lines.extend(
            [
                f"## Кейс {index:02d}",
                "",
                f"**Вопрос:** {old['question']}",
                f"**Расклад:** {facts['spread_title']}",
                "",
                "### Версия A",
                "",
                render_reading(version_a, facts),
                "",
                "### Версия B",
                "",
                render_reading(version_b, facts),
                "",
                "### Оценка кейса",
                "",
                "| Критерий | Версия A (1–5) | Версия B (1–5) |",
                "|---|---:|---:|",
                "| Точность карты |  |  |",
                "| Соответствие позиции |  |  |",
                "| Связь с вопросом |  |  |",
                "| Обоснованность |  |  |",
                "| Ясность |  |  |",
                "",
                "Серьёзные ошибки и точные цитаты: ",
                "",
                "Предпочтение: **A / B / равенство**",
                "",
                "---",
                "",
            ]
        )
    lines.extend(
        [
            "## Итог рецензента",
            "",
            "- Какая версия в целом точнее? A / B / равенство",
            "- В какой версии меньше неподтверждённых утверждений? A / B / равенство",
            "- Какие повторяющиеся ошибки вы заметили?",
            "- Можно ли отправлять такие трактовки клиенту без ручной проверки? Да / Нет",
            "- Почему?",
            "",
        ]
    )
    return "\n".join(lines), key


def main() -> None:
    baseline = load_jsonl(BASELINE)
    current = load_jsonl(CURRENT)
    if len(baseline) != 25 or len(current) != 25:
        raise RuntimeError(
            "Нужно ровно 25 завершённых сценариев: "
            f"baseline={len(baseline)}, current={len(current)}"
        )
    scenario_ids = sorted(baseline)
    if set(scenario_ids) != set(current):
        raise RuntimeError("Baseline и current содержат разные scenario_id")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    answer_key: dict[str, Any] = {"packs": {}}
    for reviewer in (1, 2):
        document, key = build_reviewer_pack(reviewer, baseline, current, scenario_ids)
        (OUTPUT / f"reviewer_{reviewer}.md").write_text(document, encoding="utf-8")
        answer_key["packs"][str(reviewer)] = key
    (OUTPUT / "answer_key.json").write_text(
        json.dumps(answer_key, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT / "README.md").write_text(
        "# Пакет независимой оценки\n\n"
        "Передайте `reviewer_1.md` и `reviewer_2.md` двум разным рецензентам. "
        "Не передавайте им `answer_key.json` и не раскрывайте, какая версия новая. "
        "Пусть каждый заполнит свою форму самостоятельно. После получения обеих оценок "
        "сопоставьте ответы с ключом. Все 25 кейсов синтетические; личные пользовательские "
        "расклады и данные клиентов в пакет не включены.\n",
        encoding="utf-8",
    )
    print(f"Created blinded review packs in {OUTPUT}")


if __name__ == "__main__":
    main()
