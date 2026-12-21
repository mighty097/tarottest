"""Run local-model regression scenarios through the complete structured pipeline."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.services.structured_reading import interpret_structured_reading

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "benchmarks" / "gold_scenarios_v2.jsonl"
OUTPUT = ROOT / "benchmarks" / "validator_regression_runs_2026-12-21.jsonl"
REPORT = ROOT / "benchmarks" / "validator_regression_report_2026-12-21.md"
SCENARIO_IDS = (
    "g11_yes_no_reversed",
    "g16_three_situation_obstacle_advice",
    "g05_two_pairs_silent",
    "g08_courts_many",
    "g22_horseshoe_7",
    "g24_celtic_cross",
    "g12_year13_clarifier_14",
    "g13_injection_in_question",
)


def main() -> None:
    settings = get_settings()
    if not settings.ollama_host.startswith(
        ("http://localhost", "http://127.0.0.1", "http://[::1]")
    ):
        raise RuntimeError(f"Refusing non-local Ollama endpoint: {settings.ollama_host}")
    scenarios = {
        item["id"]: item
        for item in (
            json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line
        )
    }
    records: list[dict[str, Any]] = []
    for scenario_id in SCENARIO_IDS:
        scenario = scenarios[scenario_id]
        draws = [
            {
                "position_n": index,
                "card_id": item["card_id"],
                "reversed": item["reversed"],
            }
            for index, item in enumerate(scenario["draw"], start=1)
        ]
        token_budget = min(3072, max(512, 256 + len(draws) * 190))
        runtime = {
            "ollama_chat_model": "qwen3.5:9b",
            "temperature": 0.35,
            "max_interpretation_tokens": token_budget,
            "ollama_num_ctx": 8192,
            "keep_alive": "30m",
            "max_interpretation_chars": 2500,
        }
        payload = {
            "question": scenario.get("question")
            or "Помоги осмыслить ситуацию без категоричного прогноза.",
            "deck": "jane_austen",
            "spread_id": scenario["spread_id"],
            "clarifier": bool(scenario["clarifier"]),
            "draws": draws,
            "runtime_settings": runtime,
        }
        started = time.perf_counter()
        error = None
        result: dict[str, Any] | None = None
        try:
            result = interpret_structured_reading(payload)
        except Exception as exc:  # noqa: BLE001 - failures are benchmark data
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        expected = [
            (item["card_id"], "reversed" if item["reversed"] else "upright")
            for item in scenario["draw"]
        ]
        actual = [
            (item.get("card_id"), item.get("orientation"))
            for item in (result or {}).get("structured", {}).get("positions", [])
        ]
        records.append(
            {
                "scenario_id": scenario_id,
                "spread_id": scenario["spread_id"],
                "cards": len(draws),
                "model": runtime["ollama_chat_model"],
                "temperature": runtime["temperature"],
                "max_output_tokens": token_budget,
                "elapsed_ms": elapsed_ms,
                "calls": (result or {}).get("calls", 0),
                "model_metrics": (result or {}).get("model_metrics", {}),
                "identity_match": actual == expected,
                "flags": (result or {}).get("flag_details", []),
                "text": (result or {}).get("text", ""),
                "raw_model_responses": (result or {}).get("raw_model_responses", []),
                "error": error,
            }
        )
        OUTPUT.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )
        print(
            f"{scenario_id:36} cards={len(draws):2} calls={records[-1]['calls']} "
            f"elapsed={elapsed_ms / 1000:6.1f}s identity={records[-1]['identity_match']} "
            f"flags={len(records[-1]['flags'])} error={error or '-'}",
            flush=True,
        )

    OUTPUT.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    successful = [item for item in records if not item["error"]]
    durations = [item["elapsed_ms"] for item in successful]
    calls = sum(item["calls"] for item in successful)
    identities = sum(bool(item["identity_match"]) for item in successful)
    by_code: dict[str, int] = {}
    for record in successful:
        for flag in record["flags"]:
            by_code[flag["code"]] = by_code.get(flag["code"], 0) + 1
    lines = [
        "# Structured pipeline validator regression — 21 декабря 2026",
        "",
        "Локальный Ollama; `qwen3.5:9b`; temperature 0.35; num_ctx 8192; "
        "num_predict ограничен динамически по количеству карт (512–3072).",
        "Проверялся полный structured pipeline, включая точечный repair и итоговые валидаторы.",
        (
            "Все вопросы взяты из синтетического gold-набора; живые пользовательские данные "
            "и БД не использовались."
        ),
        "",
        f"- Сценариев успешно: **{len(successful)}/{len(records)}**.",
        f"- Совпадение ID/ориентаций: **{identities}/{len(successful)}**.",
        f"- Всего модельных вызовов с repair: **{calls}**.",
        (
            f"- Время: p50 **{statistics.median(durations) / 1000:.1f} с**; "
            f"max **{max(durations) / 1000:.1f} с**."
        )
        if durations
        else "- Время: нет успешных запусков.",
        "",
        "## Сценарии",
        "",
        "| ID | Карт | Время, с | Calls | ID/orientation | Flags | Ошибка |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for item in records:
        lines.append(
            f"| {item['scenario_id']} | {item['cards']} | {item['elapsed_ms'] / 1000:.1f} | "
            f"{item['calls']} | {'OK' if item['identity_match'] else 'FAIL'} | "
            f"{len(item['flags'])} | {item['error'] or '—'} |"
        )
    lines.extend(["", "## Классы предупреждений", ""])
    lines.extend(f"- `{code}`: {count}" for code, count in sorted(by_code.items()))
    lines.extend(
        [
            "",
            "## Ограничения",
            "",
            (
                "- Наличие review-флага не означает автоматически ошибку модели; "
                "часть флагов требует ручной оценки."
            ),
            (
                "- Совпадение идентификаторов и ориентаций подтверждает только структурную "
                "корректность, не качество смысла."
            ),
            (
                "- Это локальная регрессионная выборка, а не приёмка сервиса "
                "и не разрешение на автоотправку."
            ),
            "- Автоотправка не включалась; Telegram и внешние endpoints не вызывались.",
            "",
        ]
    )
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUTPUT.relative_to(ROOT)} and {REPORT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
