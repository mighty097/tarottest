#!/usr/bin/env python3
"""Минимальный пример RAG для датасета «Таро Джейн Остин» на локальной Ollama.

Нужны:  pip install requests numpy
        ollama pull bge-m3            # модель эмбеддингов (многоязычная, хорошо понимает русский)
        ollama pull <ваша чат-модель> # например, qwen3:8b; задаётся переменной CHAT_MODEL

Команды:
  python rag_demo.py index
  python rag_demo.py ask  "Вопрос" --spread three_ppf --cards "Шут, Башня, Мир"
  python rag_demo.py draw "Вопрос" --spread celtic_cross
  python rag_demo.py ... --dry-run    # показать собранный промпт, не обращаясь к Ollama

Переменные окружения: OLLAMA_HOST (http://localhost:11434), EMBED_MODEL (bge-m3),
CHAT_MODEL (qwen3.5:9b).
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CACHE = DATA / ".cache" / "rag_demo"
CACHE.mkdir(parents=True, exist_ok=True)
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3:8b")
INDEX_VEC = CACHE / "index_vectors.npy"
INDEX_IDS = CACHE / "index_ids.json"
ALWAYS = ["rule_reading_algorithm", "rule_reversals"]


def load_jsonl(name):
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(s):
    return " ".join(s.lower().replace("ё", "е").replace(",", " ").split())


def embed(texts):
    import numpy as np

    r = httpx.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts}, timeout=600)
    r.raise_for_status()
    m = np.array(r.json()["embeddings"], dtype="float32")
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def cmd_index(_args):
    import numpy as np

    docs = load_jsonl("knowledge_base.jsonl")
    vecs = []
    for i in range(0, len(docs), 16):
        vecs.append(embed([d["text"] for d in docs[i : i + 16]]))
        print(f"embedded {min(i + 16, len(docs))}/{len(docs)}", file=sys.stderr)
    np.save(INDEX_VEC, np.vstack(vecs))
    INDEX_IDS.write_text(json.dumps([d["id"] for d in docs]), encoding="utf-8")
    print("index saved:", INDEX_VEC.name)


def semantic_search(query, k):
    import numpy as np

    if not INDEX_VEC.exists():
        sys.exit("Нет индекса. Сначала выполните: python rag_demo.py index")
    mat = np.load(INDEX_VEC)
    ids = json.loads(INDEX_IDS.read_text(encoding="utf-8"))
    scores = mat @ embed([query])[0]
    return [ids[i] for i in np.argsort(-scores)[:k]]


def card_index(cards):
    idx = {}
    for c in cards:
        for key in [c["id"], c["name_ru"], c["name_en"]] + c["aliases_ru"]:
            idx[norm(key)] = c
    return idx


def build_prompt(question, spread_id, card_names, dry_run):
    kb = {d["id"]: d for d in load_jsonl("knowledge_base.jsonl")}
    cards = load_jsonl("cards.jsonl")
    spreads = {s["id"]: s for s in load_jsonl("spreads.jsonl")}
    cidx = card_index(cards)
    picked = []
    for name in card_names:
        c = cidx.get(norm(name))
        if not c:
            sys.exit(
                f"Карта не найдена: {name!r}. Используйте русское или английское название "
                "из data/cards.jsonl"
            )
        picked.append(c)
    spread = spreads.get(spread_id) if spread_id else None
    if spread_id and not spread:
        sys.exit("Нет такого расклада. Доступные: " + ", ".join(spreads))
    lines = [f"Вопрос: {question}"]
    ctx_ids = list(ALWAYS)
    if spread:
        lines.append(f"Расклад: {spread['name_ru']}")
        ctx_ids.append("spread_" + spread["id"])
    lines.append("Выпавшие карты:")
    for i, c in enumerate(picked):
        pos = (
            spread["positions"][i]["title"]
            if spread and i < len(spread["positions"])
            else f"позиция {i + 1}"
        )
        lines.append(f"{i + 1}. {pos}: {c['name_ru']} ({c['name_en']})")
        ctx_ids.append(c["id"])
    if not dry_run:
        for did in semantic_search(question, 3):
            if did not in ctx_ids:
                ctx_ids.append(did)
    context = "\n\n".join(f"[{kb[i]['title']}]\n{kb[i]['text']}" for i in ctx_ids)
    return (
        "\n".join(lines)
        + "\n\nМатериалы из базы знаний:\n\n"
        + context
        + "\n\nСделай трактовку расклада по алгоритму."
    )


def chat(system, user):
    r = httpx.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "think": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        timeout=1800,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def run(question, spread_id, card_names, dry_run):
    system = (DATA / "system_prompt_ru.md").read_text(encoding="utf-8")
    prompt = build_prompt(question, spread_id, card_names, dry_run)
    if dry_run:
        print(prompt)
        return
    print(chat(system, prompt))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    for name in ("ask", "draw"):
        p = sub.add_parser(name)
        p.add_argument("question")
        p.add_argument("--spread", default="three_ppf" if name == "draw" else None)
        p.add_argument("--dry-run", action="store_true")
        if name == "ask":
            p.add_argument(
                "--cards", required=True, help="Названия карт через запятую в порядке позиций"
            )
    a = ap.parse_args()
    if a.cmd == "index":
        cmd_index(a)
    elif a.cmd == "ask":
        run(a.question, a.spread, [x.strip() for x in a.cards.split(",") if x.strip()], a.dry_run)
    else:
        spreads = {s["id"]: s for s in load_jsonl("spreads.jsonl")}
        s = spreads.get(a.spread)
        if not s or not s["positions"]:
            sys.exit(
                "Для draw нужен расклад с позициями. Доступные: "
                + ", ".join(k for k, v in spreads.items() if v["positions"])
            )
        drawn = random.sample(load_jsonl("cards.jsonl"), len(s["positions"]))
        run(a.question, a.spread, [c["id"] for c in drawn], a.dry_run)


if __name__ == "__main__":
    main()
