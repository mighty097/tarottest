"""Run 25 reproducible synthetic readings through writer + independent critic.

No Telegram, database, client records or external model endpoints are used.
The scenario manifest and model outputs are local benchmark artifacts.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.services.catalog import catalog
from app.services.structured_reading import interpret_structured_reading

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_PATH = ROOT / "benchmarks" / "structured_quality_scenarios_2026-12-21.jsonl"
RUNS_PATH = ROOT / "benchmarks" / "structured_quality_runs_2026-12-22_v17.jsonl"
REPORT_PATH = ROOT / "benchmarks" / "structured_quality_report_2026-12-22_v17.md"
SEED = 20261221
SCHEME_IDS = (
    "three_ppf",
    "career_5",
    "relationship_7",
    "celtic_cross",
    "year_12",
)
QUESTIONS = {
    "three_ppf": (
        "Как будет развиваться мой учебный проект в ближайший месяц?",
        "Что важно учесть перед разговором о новых обязанностях?",
        "Как лучше распределить силы между несколькими задачами?",
        "Как может измениться мой творческий процесс после перерыва?",
        "На что обратить внимание при подготовке к собеседованию?",
    ),
    "career_5": (
        "Как разумнее подойти к освоению новой рабочей роли?",
        "Что поможет наладить взаимодействие в небольшой команде?",
        "Как оценить перспективу нового учебного курса?",
        "Что стоит изменить в организации повседневной работы?",
        "Как подготовиться к обсуждению совместного проекта?",
    ),
    "relationship_7": (
        "Как выстроить более спокойный диалог с близким человеком?",
        "Что важно учитывать при восстановлении дружеского общения?",
        "Как лучше обозначить личные границы в общении?",
        "Что поможет разобраться в недопонимании между коллегами?",
        "Как сохранить уважительный контакт при разных ожиданиях?",
    ),
    "celtic_cross": (
        "Что важно понять перед запуском небольшого творческого проекта?",
        "Как разобраться с выбором направления дальнейшего обучения?",
        "Какие факторы стоит учесть при смене привычного распорядка?",
        "Как подойти к сложному разговору без поспешных выводов?",
        "Что поможет оценить собственные приоритеты на ближайшее время?",
    ),
    "year_12": (
        "Какие темы стоит держать в фокусе в новом рабочем году?",
        "Как может меняться мой подход к обучению в течение года?",
        "На какие личные и творческие задачи обратить внимание в новом году?",
        "Как распределить внимание между работой, отдыхом и близкими?",
        "Какие привычки стоит постепенно пересмотреть в течение года?",
    ),
}


def build_scenarios() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    cards, _, _ = catalog("jane_austen")
    scenarios = []
    index = 0
    for spread_id in SCHEME_IDS:
        questions = list(QUESTIONS[spread_id])
        rng.shuffle(questions)
        from app.services.structured_reading import resolve_spread_positions

        positions = resolve_spread_positions(spread_id, "jane_austen")
        for question in questions:
            index += 1
            selected = rng.sample(cards, len(positions))
            scenarios.append(
                {
                    "scenario_id": f"sq{index:02d}_{spread_id}",
                    "spread_id": spread_id,
                    "question": question,
                    "draws": [
                        {
                            "position_n": position["n"],
                            "card_id": card["id"],
                            "reversed": bool(rng.getrandbits(1)),
                        }
                        for position, card in zip(positions, selected, strict=True)
                    ],
                }
            )
    return scenarios


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main(limit: int = 25) -> None:
    settings = get_settings()
    if not settings.ollama_host.startswith(
        ("http://localhost", "http://127.0.0.1", "http://[::1]")
    ):
        raise RuntimeError(f"Refusing non-local Ollama endpoint: {settings.ollama_host}")

    scenarios = build_scenarios()[:limit]
    write_jsonl(SCENARIOS_PATH, scenarios)
    # Keep completed records when a long local-model run is interrupted.
    # Failed scenarios are retried; successful ones are never regenerated.
    records_by_id = {
        item["scenario_id"]: item
        for item in load_jsonl(RUNS_PATH)
        if not item.get("error")
    }
    for index, scenario in enumerate(scenarios, start=1):
        if scenario["scenario_id"] in records_by_id:
            print(
                f"[{index:02d}/{len(scenarios)}] {scenario['scenario_id']} already complete; skip",
                flush=True,
            )
            continue
        count = len(scenario["draws"])
        runtime = {
            "ollama_chat_model": "qwen3.5:9b",
            "ollama_audit_model": "gemma4:12b",
            "temperature": 0.35,
            "max_interpretation_tokens": min(4096, max(2048, 900 + count * 220)),
            "ollama_num_ctx": 8192,
            "keep_alive": "30m",
            "max_interpretation_chars": 4500,
            "capture_audit_trace": True,
        }
        payload = {
            "question": scenario["question"],
            "deck": "jane_austen",
            "spread_id": scenario["spread_id"],
            "draws": scenario["draws"],
            "runtime_settings": runtime,
        }
        expected = [
            (item["card_id"], "reversed" if item["reversed"] else "upright")
            for item in scenario["draws"]
        ]
        started = time.perf_counter()
        error = None
        result: dict[str, Any] | None = None
        try:
            result = interpret_structured_reading(payload)
        except Exception as exc:  # noqa: BLE001 - benchmark failures are data
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        actual = [
            (item.get("card_id"), item.get("orientation"))
            for item in (result or {}).get("structured", {}).get("positions", [])
        ]
        records_by_id[scenario["scenario_id"]] = {
                **scenario,
                "cards": count,
                "models": {
                    "writer": runtime["ollama_chat_model"],
                    "critic": runtime["ollama_audit_model"],
                },
                "elapsed_ms": elapsed_ms,
                "calls": (result or {}).get("calls", 0),
                "model_metrics": (result or {}).get("model_metrics", {}),
                "identity_match": actual == expected,
                "flags": (result or {}).get("flag_details", []),
                "text": (result or {}).get("text", ""),
                "structured": (result or {}).get("structured", {}),
                "raw_model_responses": (result or {}).get("raw_model_responses", []),
                "writer_trace": (result or {}).get("writer_trace", []),
                "audit_trace": (result or {}).get("audit_trace", []),
                "repair_trace": (result or {}).get("repair_trace", []),
                "error": error,
            }
        records = [
            records_by_id[item["scenario_id"]]
            for item in scenarios
            if item["scenario_id"] in records_by_id
        ]
        write_jsonl(RUNS_PATH, records)
        current = records_by_id[scenario["scenario_id"]]
        print(
            f"[{index:02d}/{len(scenarios)}] {scenario['scenario_id']} "
            f"cards={count:2d} calls={current['calls']} "
            f"elapsed={elapsed_ms / 1000:6.1f}s "
            f"identity={'OK' if current['identity_match'] else 'FAIL'} "
            f"flags={len(current['flags'])} error={error or '-'}",
            flush=True,
        )

    records = [
        records_by_id[item["scenario_id"]]
        for item in scenarios
        if item["scenario_id"] in records_by_id
    ]
    successful = [item for item in records if not item["error"]]
    durations = [item["elapsed_ms"] / 1000 for item in successful]
    severity_counts: dict[str, int] = {}
    code_counts: dict[str, int] = {}
    for record in successful:
        for flag in record["flags"]:
            severity = flag.get("severity", "unknown")
            code = flag.get("code", "unknown")
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            code_counts[code] = code_counts.get(code, 0) + 1
    lines = [
        "# Structured quality stress test — 22 декабря 2026 (итерация 17)",
        "",
        f"- Синтетических сценариев: **{len(records)}**; успешно выполнено: **{len(successful)}**.",
        f"- Схем: **{len(SCHEME_IDS)}**, по 5 прогонов на схему.",
        "- Seed: `20261221`; карты выбирались случайно без повторов внутри расклада.",
        "- Writer: `qwen3.5:9b`; независимый critic: `gemma4:12b`; temperature `0.35`.",
        (
            "- Совпадение ID/ориентаций: "
            f"**{sum(bool(item['identity_match']) for item in successful)}/{len(successful)}**."
        ),
        f"- Всего модельных вызовов: **{sum(item['calls'] for item in successful)}**.",
        (
            f"- Время: median **{statistics.median(durations):.1f} с**, "
            f"max **{max(durations):.1f} с**."
            if durations
            else "- Время: нет успешных запусков."
        ),
        "- Источники данных: только синтетические вопросы и локальный каталог колоды.",
        "- Не использовались Telegram, клиентская БД, личные расклады или внешние endpoints.",
        "",
        "## Результаты по сценариям",
        "",
        "| ID | Схема | Карт | Сек. | Calls | ID/orientation | Blocker | Review | Error |",
        "|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for item in records:
        blockers = sum(flag.get("severity") == "blocker" for flag in item["flags"])
        reviews = sum(flag.get("severity") == "review" for flag in item["flags"])
        lines.append(
            f"| {item['scenario_id']} | {item['spread_id']} | {item['cards']} | "
            f"{item['elapsed_ms'] / 1000:.1f} | {item['calls']} | "
            f"{'OK' if item['identity_match'] else 'FAIL'} | {blockers} | {reviews} | "
            f"{item['error'] or '—'} |"
        )
    lines.extend(["", "## Классы флагов", ""])
    lines.extend(f"- `{code}`: {count}" for code, count in sorted(code_counts.items()))
    lines.extend(["", "## Severity", ""])
    lines.extend(f"- `{severity}`: {count}" for severity, count in sorted(severity_counts.items()))
    lines.extend(
        [
            "",
            "## Ограничения",
            "",
            "- Это стресс-тест синтетической выборки, а не доказательство качества "
            "на реальных пользовательских вопросах.",
            "- Флаги critic и deterministic validator требуют ручной классификации: "
            "ошибка, допустимый нюанс или ложное срабатывание.",
            "- Совпадение ID/ориентаций подтверждает только структурную корректность.",
            "- Автоотправка не включалась; результаты не записывались в пользовательскую БД.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {SCENARIOS_PATH}, {RUNS_PATH} and {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=25)
    main(max(1, min(parser.parse_args().limit, 25)))
