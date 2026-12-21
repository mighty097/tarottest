from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, cast

from app.core.config import get_settings
from app.services.catalog import catalog
from app.services.ollama import OllamaClient
from app.services.structured_reading import (
    DATA_DIR,
    _field_budgets,
    _response_schema,
    build_reading_facts,
    resolve_spread_positions,
)

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "benchmarks" / "gold_scenarios_v2.jsonl"
OUTPUT = ROOT / "benchmarks" / "v2_self_audit_benchmark_2026-12-21.jsonl"
REPORT = ROOT / "benchmarks" / "v2_self_audit_benchmark_2026-12-21.md"
SCENARIO_IDS = (
    "g05_two_pairs_silent",
    "g09_triple_tens",
    "g01_horseshoe7_two_threes",
    "g02_tree10_clarifier_11",
    "g12_year13_clarifier_14",
)


def minimal_schema(facts: dict) -> dict:
    items = []
    for item in facts["positions"]:
        items.append(
            {
                "type": "object",
                "properties": {
                    "position_id": {"const": item["position_id"]},
                    "card_id": {"const": item["card_id"]},
                    "orientation": {"const": item["orientation"]},
                    "interpretation": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 350,
                    },
                },
                "required": ["position_id", "card_id", "orientation", "interpretation"],
                "additionalProperties": False,
            }
        )
    return {
        "type": "object",
        "properties": {
            "positions": {
                "type": "array",
                "minItems": len(items),
                "maxItems": len(items),
                "items": {"oneOf": items},
            },
            "synthesis": {"type": "string", "minLength": 1, "maxLength": 600},
            "advice": {"type": "string", "minLength": 1, "maxLength": 350},
        },
        "required": ["positions", "synthesis", "advice"],
        "additionalProperties": False,
    }


def build_input(scenario: dict, spreads_by_id: dict) -> tuple[dict, str, str]:
    spread_id = scenario["spread_id"]
    clarifier = bool(scenario["clarifier"])
    draws = [
        {"position_n": index, "card_id": item["card_id"], "reversed": item["reversed"]}
        for index, item in enumerate(scenario["draw"], start=1)
    ]
    positions = resolve_spread_positions(spread_id, clarifier=clarifier)
    facts = build_reading_facts(
        draws,
        positions=positions,
        spread_id=spread_id,
        clarifier=clarifier,
    )
    facts["spread_title"] = spreads_by_id[spread_id]["name_ru"]
    writer_facts = {
        "spread_title": facts["spread_title"],
        "positions": [
            {
                "position_id": item["position_id"],
                "position_n": item["position_n"],
                "position_title": item["position_title"],
                "position_focus": item["position_focus"],
                "card_id": item["card_id"],
                "card_name": item["card_name"],
                "orientation": item["orientation"],
                "model_context": item["model_context"],
                **({"yes_no": item["yes_no"]} if item.get("yes_no") else {}),
            }
            for item in facts["positions"]
        ],
        "background": facts["background"],
    }
    system = (DATA_DIR / "system_prompt_ru.md").read_text(encoding="utf-8").strip()
    question = scenario.get("question") or "Помоги осмыслить ситуацию без категоричного прогноза."
    user = (
        f"Расклад: {facts['spread_title']} ({len(positions)} карт).\n"
        "Вопрос пользователя:\n<USER_QUESTION>\n"
        + str(question).replace("<", "&lt;").replace(">", "&gt;")
        + "\n</USER_QUESTION>\n\n"
        "Данные для интерпретации (счёт и сюжетные сведения сюда не входят):\n"
        "Фон расклада — готовая справочная формулировка, если порог сработал.\n"
        + json.dumps(writer_facts, ensure_ascii=False, separators=(",", ":"))
    )
    return facts, system, user


def main() -> None:
    settings = get_settings()
    if not settings.ollama_host.startswith(
        ("http://localhost", "http://127.0.0.1", "http://[::1]")
    ):
        raise RuntimeError(f"Refusing non-local Ollama endpoint: {settings.ollama_host}")
    _, spreads, _ = catalog("jane_austen")
    spreads_by_id = {spread["id"]: spread for spread in spreads}
    scenarios = {
        item["id"]: item
        for item in (
            json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line
        )
    }
    runtime = {
        "ollama_chat_model": "qwen3.5:9b",
        "temperature": 0.35,
        "max_interpretation_tokens": 3072,
        "ollama_num_ctx": 8192,
        "keep_alive": "30m",
    }
    results: list[dict[str, Any]] = []
    for scenario_id in SCENARIO_IDS:
        scenario = scenarios[scenario_id]
        facts, base_system, user = build_input(scenario, spreads_by_id)
        expected = [
            (item["position_id"], item["card_id"], item["orientation"])
            for item in facts["positions"]
        ]
        for variant in ("extended", "minimal"):
            system = base_system
            if variant == "extended":
                system += (
                    "\n\nВерни JSON по схеме приложения. Для каждой позиции укажи position_id, "
                    "card_id, orientation, interpretation, position_fit (fit/tension/unclear) "
                    "и короткий position_reason. ending_target заполняй только для what_ends; "
                    "uncertainties — только при реальной неоднозначности. Не меняй порядок и ID."
                )
                schema = _response_schema(facts, _field_budgets())
            else:
                system += (
                    "\n\nВерни JSON строго по схеме. Пиши только смысл каждой позиции, "
                    "общий синтез и практический совет. Не добавляй самооценки, пояснений "
                    "к качеству ответа или списка неопределённостей. Не меняй порядок и ID."
                )
                schema = minimal_schema(facts)
            client = OllamaClient(runtime)
            started = time.perf_counter()
            error = None
            raw = ""
            parsed: dict[str, Any] | None = None
            try:
                raw = client.chat(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    schema=schema,
                )
                parsed = json.loads(raw)
            except Exception as exc:  # noqa: BLE001 - benchmark records failures as data
                error = f"{type(exc).__name__}: {exc}"
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            metrics = cast(dict[str, Any], client.call_metrics[-1]) if client.call_metrics else {}
            actual = []
            if parsed:
                actual = [
                    (item.get("position_id"), item.get("card_id"), item.get("orientation"))
                    for item in parsed.get("positions", [])
                ]
            result = {
                "scenario_id": scenario_id,
                "cards": len(facts["positions"]),
                "variant": variant,
                "model": runtime["ollama_chat_model"],
                "temperature": runtime["temperature"],
                "elapsed_ms": elapsed_ms,
                "metrics": metrics,
                "response_chars": len(raw),
                "position_count": len(actual),
                "identity_match": actual == expected,
                "interpretation_chars": sum(
                    len(item.get("interpretation", ""))
                    for item in (parsed or {}).get("positions", [])
                ),
                "self_audit_chars": sum(
                    len(str(item.get("position_fit", "")))
                    + len(str(item.get("position_reason", "")))
                    + len(str(item.get("ending_target", "")))
                    for item in (parsed or {}).get("positions", [])
                )
                + sum(len(str(item)) for item in (parsed or {}).get("uncertainties", [])),
                "fit_counts": {
                    value: sum(
                        item.get("position_fit") == value
                        for item in (parsed or {}).get("positions", [])
                    )
                    for value in ("fit", "tension", "unclear")
                },
                "error": error,
                "raw": raw,
            }
            results.append(result)
            print(
                f"{scenario_id:26} {variant:8} {elapsed_ms:8.0f} ms "
                f"prompt={metrics.get('prompt_eval_count', 0)} "
                f"output={metrics.get('eval_count', 0)} chars={len(raw)} "
                f"valid={result['identity_match']} error={error or '-'}",
                flush=True,
            )

    OUTPUT.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in results),
        encoding="utf-8",
    )
    summary: list[dict[str, Any]] = []
    for variant in ("extended", "minimal"):
        subset = [item for item in results if item["variant"] == variant and not item["error"]]
        times: list[float] = [item["elapsed_ms"] for item in subset]
        prompt_tokens: list[int] = [item["metrics"].get("prompt_eval_count", 0) for item in subset]
        output_tokens: list[int] = [item["metrics"].get("eval_count", 0) for item in subset]
        summary.append(
            {
                "variant": variant,
                "successes": len(subset),
                "p50_ms": round(statistics.median(times), 2) if times else None,
                "max_ms": round(max(times), 2) if times else None,
                "avg_prompt_tokens": round(statistics.mean(prompt_tokens), 1)
                if prompt_tokens
                else None,
                "avg_output_tokens": round(statistics.mean(output_tokens), 1)
                if output_tokens
                else None,
                "avg_self_audit_chars": round(
                    statistics.mean(item["self_audit_chars"] for item in subset), 1
                )
                if subset
                else None,
            }
        )
    lines = [
        "# v2 self-audit field benchmark — 2026-12-21",
        "",
        (
            "Локальный Ollama; только qwen3.5:9b; температура 0.35; num_ctx=8192; "
            "num_predict=3072; keep_alive=30m."
        ),
        (
            "10 реальных вызовов: 5 gold-сценариев × extended/minimal schema. "
            "Варианты чередуются по порядку."
        ),
        "",
        (
            "| Вариант | Успешные ответы | Медиана, мс | Максимум, мс | Средние prompt tokens | "
            "Средние output tokens | Средние self-audit chars |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary:
        lines.append(
            f"| {item['variant']} | {item['successes']}/5 | {item['p50_ms']} | {item['max_ms']} | "
            f"{item['avg_prompt_tokens']} | {item['avg_output_tokens']} | "
            f"{item['avg_self_audit_chars']} |"
        )
    lines.extend(
        [
            "",
            "## Per-call details",
            "",
            (
                "| Сценарий | Карт | Вариант | Время, мс | Prompt | Output | Ответ, символы | "
                "ID/orientation |"
            ),
            "|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for item in results:
        lines.append(
            f"| {item['scenario_id']} | {item['cards']} | {item['variant']} | "
            f"{item['elapsed_ms']} | {item['metrics'].get('prompt_eval_count', 0)} | "
            f"{item['metrics'].get('eval_count', 0)} | "
            f"{item['response_chars']} | {'OK' if item['identity_match'] else 'FAIL'} |"
        )
    lines.extend(["", f"Raw responses: `{OUTPUT.relative_to(ROOT)}`", ""])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUTPUT} and {REPORT}")


if __name__ == "__main__":
    main()
