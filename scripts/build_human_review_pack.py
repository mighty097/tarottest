"""Build a blind, position-level human review pack from a completed local benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from app.services.catalog import catalog
from app.services.structured_reading import build_reading_facts, resolve_spread_positions

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ROOT / "benchmarks" / "structured_quality_runs_2026-12-22_v26.jsonl"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "human_review_v26"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return sorted((row for row in rows if not row.get("error")), key=lambda row: row["scenario_id"])


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_pack(runs_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _, spreads, _ = catalog("jane_austen")
    spread_names = {item["id"]: item["name_ru"] for item in spreads}
    position_rows: list[dict[str, Any]] = []
    reading_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []

    for scenario_index, run in enumerate(load_rows(runs_path), start=1):
        reading_id = f"R{scenario_index:03d}"
        spread_positions = resolve_spread_positions(run["spread_id"], "jane_austen")
        facts = build_reading_facts(run["draws"], positions=spread_positions)
        spread_name = spread_names.get(run["spread_id"], run["spread_id"])
        generated_by_id = {
            item["position_id"]: item
            for item in run.get("structured", {}).get("positions", [])
        }
        key_rows.append({"review_id": reading_id, "scenario_id": run["scenario_id"]})
        reading_rows.append(
            {
                "review_id": reading_id,
                "spread": spread_name,
                "question": run["question"],
                "synthesis": run.get("structured", {}).get("synthesis", ""),
                "advice": run.get("structured", {}).get("advice", ""),
                "overall_coherence_1_5": "",
                "overall_reliability_1_5": "",
                "critical_error_yes_no": "",
                "notes": "",
            }
        )

        for position_index, fact in enumerate(facts["positions"], start=1):
            generated = generated_by_id.get(fact["position_id"], {})
            review_id = f"P{len(position_rows) + 1:04d}"
            key_rows.append({"review_id": review_id, "scenario_id": run["scenario_id"]})
            position_rows.append(
                {
                    "review_id": review_id,
                    "reading_review_id": reading_id,
                    "spread": spread_name,
                    "question": run["question"],
                    "position_number": position_index,
                    "position_title": fact["position_title"],
                    "position_focus": fact["position_focus"],
                    "response_contract": fact["response_contract"],
                    "card": fact["card_name"],
                    "orientation": fact["orientation"],
                    "verified_meaning": fact["meaning"],
                    "verified_keywords": "; ".join(fact["keywords"]),
                    "interpretation": generated.get("interpretation", ""),
                    "meaning_accuracy_1_5": "",
                    "position_fit_1_5": "",
                    "groundedness_1_5": "",
                    "clarity_1_5": "",
                    "critical_error_yes_no": "",
                    "notes": "",
                }
            )

    write_csv(
        output_dir / "positions_blind.csv",
        [
            "review_id", "reading_review_id", "spread", "question", "position_number",
            "position_title", "position_focus", "response_contract", "card", "orientation",
            "verified_meaning", "verified_keywords", "interpretation", "meaning_accuracy_1_5",
            "position_fit_1_5", "groundedness_1_5", "clarity_1_5",
            "critical_error_yes_no", "notes",
        ],
        position_rows,
    )
    write_csv(
        output_dir / "readings_blind.csv",
        [
            "review_id", "spread", "question", "synthesis", "advice", "overall_coherence_1_5",
            "overall_reliability_1_5", "critical_error_yes_no", "notes",
        ],
        reading_rows,
    )
    write_csv(output_dir / "review_key_private.csv", ["review_id", "scenario_id"], key_rows)
    (output_dir / "instructions.md").write_text(
        "# Независимая человеческая оценка трактовок\n\n"
        "Это слепая проверка синтетических раскладов. Проверяющему передаются только "
        "`positions_blind.csv`, `readings_blind.csv` и этот файл. **Не передавайте ему "
        "`review_key_private.csv` и не показывайте автоматические флаги, имена моделей или "
        "результаты предыдущих прогонов до завершения оценки.**\n\n"
        "## Шкала 1–5\n"
        "- **5** — точное значение карты, верная роль позиции, нет неподтверждённых деталей, "
        "текст ясный и естественный.\n"
        "- **4** — в целом верно; есть только небольшой спорный нюанс или "
        "стилистическая шероховатость.\n"
        "- **3** — смешанный результат: основа верна, но нужна заметная ручная правка.\n"
        "- **2** — существенное искажение значения/ориентации, слабое попадание в роль или "
        "несколько неподтверждённых утверждений.\n"
        "- **1** — трактовка противоречит карте, отвечает не на ту позицию "
        "или строит выдуманный сюжет.\n\n"
        "## Что считать критической ошибкой\n"
        "Отмечайте `yes`, если перепутаны карта/ориентация, центральное значение искажено, "
        "трактовка противоречит функции позиции либо символическая возможность подана как "
        "конкретный факт/гарантированная причинная история. Не отмечайте критическую ошибку "
        "только из-за личного предпочтения к стилю или иной допустимой формулировки.\n\n"
        "## Порядок\n"
        "1. Оцените каждую строку в `positions_blind.csv` по четырём шкалам "
        "и отметьте критическую ошибку.\n"
        "2. После чтения всех позиций одного расклада оцените целостность и надёжность в "
        "`readings_blind.csv`; отдельно проверьте синтез и совет.\n"
        "3. Для оценок 1–3 или критической ошибки обязательно оставьте "
        "краткую цитату/причину в `notes`.\n"
        "4. Не сверяйтесь с машинными флагами до завершения и сохранения заполненных файлов.\n\n"
        "Пустые поля оценки намеренно оставлены для проверяющего. Вопросы и расклады в пакете "
        "синтетические; пользовательские заявки и личные данные не использовались.\n",
        encoding="utf-8",
    )
    print(
        f"Created blind review pack: {len(reading_rows)} readings, "
        f"{len(position_rows)} positions -> {output_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_pack(args.runs, args.output)


if __name__ == "__main__":
    main()
