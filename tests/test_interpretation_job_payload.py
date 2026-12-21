import asyncio

from app.api import routes
from app.core.states import RequestStatus
from app.db import Draw, Interpretation, Job, Setting, TarotRequest, User
from app.services.catalog import catalog


def test_start_interpretation_queues_complete_catalog_spread_context(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    cards, spreads, _ = catalog("jane_austen")
    spread = next(item for item in spreads if item["id"] == "career_5")

    with database() as db:
        owner = User(telegram_id=543219, first_name="Анна")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.CARDS_PENDING.value,
            question="Как лучше подойти к рабочему вопросу?",
            deck="jane_austen",
            spread_json=spread,
        )
        db.add(request)
        db.flush()
        for index, card in enumerate(cards[:5], start=1):
            db.add(
                Draw(
                    request_id=request.id,
                    position_n=index,
                    card_id=card["id"],
                    reversed=index == 2,
                )
            )
        db.add(
            Setting(
                key="runtime",
                value={"ollama_chat_model": "qwen3.5:9b", "temperature": 0.45},
            )
        )
        db.flush()

        routes.start_interpretation(request.id, {"user": {"id": 1}}, db)
        job = db.query(Job).filter_by(type="interpret").one()

        assert job.payload["question"] == request.question
        assert job.payload["first_name"] == "Анна"
        assert job.payload["spread_id"] == "career_5"
        assert job.payload["spread"]["positions"] == spread["positions"]
        assert len(job.payload["draws"]) == 5
        assert job.payload["draws"][1]["reversed"] is True
        assert job.payload["runtime_settings"]["temperature"] == 0.45
        assert job.payload["runtime_settings"]["ollama_chat_model"] == "qwen3.5:9b"


def test_regeneration_reuses_saved_spread_cards_and_includes_admin_hint(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543220, first_name="Мария")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Что важно учесть?",
            deck="jane_austen",
            spread_json={
                "id": "custom_review",
                "name_ru": "Моя схема",
                "clarifier": True,
                "positions": [
                    {"n": 1, "title": "Суть", "meaning": "Главная тема"},
                    {"n": 2, "title": "Поддержка", "meaning": "Что помогает"},
                ],
            },
        )
        db.add(request)
        db.flush()
        for index, card_id in enumerate(("candles_01", "coins_02", "teacups_03"), start=1):
            db.add(
                Draw(
                    request_id=request.id,
                    position_n=index,
                    card_id=card_id,
                    reversed=False,
                )
            )
        db.flush()

        routes.regenerate_interpretation(
            request.id,
            routes.RegenerateInput(hint="Сделай совет конкретнее"),
            {"user": {"id": 1}},
            db,
        )
        job = db.query(Job).filter_by(type="interpret").one()

        assert job.payload["spread_id"] is None
        assert len(job.payload["positions"]) == 2
        assert job.payload["clarifier"] is True
        assert len(job.payload["draws"]) == 3
        assert job.payload["hint"] == "Сделай совет конкретнее"


def test_worker_result_persists_structured_facts_flags_and_metrics(database):
    with database() as db:
        owner = User(telegram_id=543221, first_name="Елена")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.INTERPRETING.value,
            question="Как подойти к задаче?",
            deck="jane_austen",
            spread_json={"id": "one_card", "positions": [{"n": 1, "title": "Совет"}]},
        )
        db.add(request)
        db.flush()
        job = Job(
            type="interpret",
            payload={"request_id": request.id},
            status="running",
            attempts=1,
        )
        db.add(job)
        db.flush()

        result = {
            "text": "Черновик трактовки",
            "model": "qwen3.5:9b",
            "pipeline": "structured",
            "structured": {"positions": [{"position_id": "position_1"}]},
            "facts": {"positions": [{"position_id": "position_1", "card_id": "candles_01"}]},
            "metrics": {"calls": 1, "elapsed_ms": 1234, "output_tokens": 84},
            "telegram_html": ["<b>Черновик</b>"],
            "flag_details": [
                {
                    "severity": "info",
                    "code": "story_evidence_missing",
                    "where": "story_layer",
                    "detail": "Нет отдельной записи.",
                    "message": "Справочная информация.",
                }
            ],
            "flags": ["Справочная информация."],
        }
        asyncio.run(routes.complete_job(job.id, routes.CompleteJob(result=result), db))
        saved = db.query(Interpretation).filter_by(request_id=request.id).one()
        db.refresh(request)

        assert saved.pipeline == "structured"
        assert saved.structured == result["structured"]
        assert saved.facts == result["facts"]
        assert saved.metrics == result["metrics"]
        assert saved.flag_details == result["flag_details"]
        assert saved.generated_text == result["text"]
        assert request.status == RequestStatus.DRAFT_READY.value
        assert saved.status == "draft"
