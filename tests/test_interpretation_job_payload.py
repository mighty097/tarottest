import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api import routes
from app.core.states import RequestStatus
from app.db import Draw, Feedback, Interpretation, Job, Setting, TarotRequest, User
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
        assert job.payload["runtime_settings"]["critic_enabled"] is False
        assert "ollama_audit_model" not in job.payload["runtime_settings"]


def test_start_interpretation_recovers_spread_ready_request_with_saved_cards(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    cards, spreads, _ = catalog("jane_austen")
    spread = next(item for item in spreads if item["id"] == "career_5")
    with database() as db:
        owner = User(telegram_id=543218, first_name="Анна")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.SPREAD_READY.value,
            deck="jane_austen",
            spread_json=spread,
        )
        db.add(request)
        db.flush()
        for index, card in enumerate(cards[:5], start=1):
            db.add(Draw(request_id=request.id, position_n=index, card_id=card["id"]))
        db.flush()

        result = routes.start_interpretation(request.id, {"user": {"id": 1}}, db)

        assert result["status"] == RequestStatus.INTERPRETING.value
        assert db.query(Job).filter_by(type="interpret", status="queued").count() == 1


def test_start_interpretation_is_idempotent_while_job_is_active(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    cards, spreads, _ = catalog("jane_austen")
    spread = next(item for item in spreads if item["id"] == "career_5")
    with database() as db:
        owner = User(telegram_id=543217, first_name="Анна")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.INTERPRETING.value,
            deck="jane_austen",
            spread_json=spread,
        )
        db.add(request)
        db.flush()
        for index, card in enumerate(cards[:5], start=1):
            db.add(Draw(request_id=request.id, position_n=index, card_id=card["id"]))
        db.add(
            Job(
                type="interpret",
                payload={"request_id": request.id},
                status="queued",
                attempts=0,
            )
        )
        db.flush()

        result = routes.start_interpretation(request.id, {"user": {"id": 1}}, db)

        assert result["already_queued"] is True
        assert db.query(Job).filter_by(type="interpret", status="queued").count() == 1


def test_worker_includes_only_opted_in_users_compact_history(database, monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(worker_lease_seconds=60, ollama_chat_model="qwen3.5:9b"),
    )
    with database() as db:
        owner = User(telegram_id=543229, first_name="Пользователь", personalization_enabled=True)
        other_owner = User(telegram_id=543230, first_name="Другой пользователь")
        db.add(owner)
        db.add(other_owner)
        db.flush()
        previous = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.SENT.value,
            question="Этот текст не должен попасть в память модели",
            spread_json={"name_ru": "Три карты"},
        )
        current = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.INTERPRETING.value,
            question="Новый вопрос",
            spread_json={"name_ru": "Новый расклад", "positions": [{"n": 1, "title": "Суть"}]},
        )
        other_previous = TarotRequest(
            user_id=other_owner.id,
            status=RequestStatus.SENT.value,
            question="Чужой вопрос",
            spread_json={"name_ru": "Чужой расклад"},
        )
        db.add_all([previous, current, other_previous])
        db.flush()
        db.add_all(
            [
                Draw(request_id=previous.id, position_n=1, card_id="candles_01", reversed=True),
                Draw(request_id=current.id, position_n=1, card_id="coins_02", reversed=False),
                Draw(
                    request_id=other_previous.id,
                    position_n=1,
                    card_id="coins_03",
                    reversed=False,
                ),
                Feedback(
                    request_id=previous.id,
                    user_id=owner.id,
                    rating="partially",
                ),
                Job(
                    type="interpret",
                    payload={"request_id": current.id},
                    status="queued",
                    attempts=0,
                ),
            ]
        )
        db.flush()

        result = asyncio.run(routes.next_job(db))
        history = result["payload"]["personalization_history"]

        assert result["payload"]["personalization_enabled"] is True
        assert len(history) == 1
        assert history[0]["spread"] == "Три карты"
        assert history[0]["cards"] == [{"card_id": "candles_01", "orientation": "reversed"}]
        assert history[0]["feedback"] == "partially"
        assert "Этот текст" not in str(history)
        assert "Чужой" not in str(history)


def test_memory_is_enabled_by_default_and_can_be_cleared_without_deleting_readings(database):
    from datetime import UTC, datetime, timedelta

    with database() as db:
        owner = User(telegram_id=543231, first_name="Клиент")
        db.add(owner)
        db.flush()
        old = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.SENT.value,
            question="Старый вопрос не попадёт в память модели",
            spread_json={"name_ru": "Старый расклад"},
            created_at=datetime.now(UTC) - timedelta(days=2),
        )
        db.add(old)
        db.flush()
        db.add(Draw(request_id=old.id, position_n=1, card_id="candles_01", reversed=False))
        db.commit()
        telegram_user = {"user": {"id": owner.telegram_id, "first_name": "Клиент"}}

        assert owner.personalization_enabled is True
        initial_memory = routes.get_my_memory(telegram_user, db)
        assert initial_memory["enabled"] is True
        assert len(initial_memory["items"]) == 1
        assert initial_memory["items"][0]["spread"] == "Старый расклад"

        recent = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.SENT.value,
            question="Не включать текст вопроса",
            spread_json={"name_ru": "Новый расклад"},
        )
        db.add(recent)
        db.flush()
        db.add(Draw(request_id=recent.id, position_n=1, card_id="coins_02", reversed=True))
        db.commit()

        memory = routes.get_my_memory(telegram_user, db)
        assert memory["enabled"] is True
        assert len(memory["items"]) == 2
        assert memory["items"][0]["spread"] == "Новый расклад"
        assert memory["items"][0]["cards"][0]["card_name"]
        assert "question" not in str(memory)

        disabled = routes.update_my_memory(
            routes.MemoryPreference(enabled=False), telegram_user, db
        )
        assert disabled["enabled"] is False
        assert len(disabled["items"]) == 2
        assert routes._personalization_history(db, owner) == []

        reenabled = routes.update_my_memory(
            routes.MemoryPreference(enabled=True), telegram_user, db
        )
        assert reenabled["enabled"] is True
        assert reenabled["items"] == []

        cleared = routes.clear_my_memory(telegram_user, db)
        assert cleared == {"cleared": True, "enabled": True, "items": []}
        assert db.get(TarotRequest, recent.id) is not None


def test_worker_does_not_send_readings_from_before_memory_consent(database, monkeypatch):
    from datetime import UTC, datetime, timedelta

    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(worker_lease_seconds=60, ollama_chat_model="qwen3.5:9b"),
    )
    with database() as db:
        owner = User(
            telegram_id=543232,
            first_name="Клиент",
            personalization_enabled=True,
            personalization_reset_at=datetime.now(UTC).replace(tzinfo=None),
        )
        db.add(owner)
        db.flush()
        previous = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.SENT.value,
            question="Не должно попасть в контекст",
            spread_json={"name_ru": "До согласия"},
            created_at=datetime.now(UTC) - timedelta(days=1),
        )
        current = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.INTERPRETING.value,
            question="Новый вопрос",
            spread_json={"name_ru": "Текущий расклад", "positions": [{"n": 1, "title": "Суть"}]},
        )
        db.add_all([previous, current])
        db.flush()
        db.add_all(
            [
                Draw(request_id=previous.id, position_n=1, card_id="candles_01", reversed=False),
                Draw(request_id=current.id, position_n=1, card_id="coins_02", reversed=False),
                Job(
                    type="interpret",
                    payload={"request_id": current.id},
                    status="queued",
                    attempts=0,
                ),
            ]
        )
        db.flush()

        result = asyncio.run(routes.next_job(db))

        assert result["payload"]["personalization_enabled"] is True
        assert result["payload"]["personalization_history"] == []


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


def test_worker_result_persists_structured_facts_flags_and_metrics(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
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
            "structured": {
                "positions": [
                    {"position_id": "position_1", "interpretation": "Исходный текст позиции"},
                    {"position_id": "position_2", "interpretation": ""},
                ]
            },
            "facts": {"positions": [{"position_id": "position_1", "card_id": "candles_01"}]},
            "metrics": {
                "calls": 1,
                "elapsed_ms": 1234,
                "output_tokens": 84,
                "diagnostic_trace": {
                    "position_causality": [
                        {"position_id": "position_1", "excerpt": "Причинная связь"}
                    ],
                    "synthesis_causality": [],
                    "repair_no_change": [],
                },
            },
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
        asyncio.run(routes.complete_job(job.id, routes.CompleteJob(attempts=1, result=result), db))
        saved = db.query(Interpretation).filter_by(request_id=request.id).one()
        db.refresh(request)

        assert saved.pipeline == "structured"
        assert saved.structured == result["structured"]
        assert saved.facts == result["facts"]
        assert saved.metrics == {
            **result["metrics"],
            "generated_position_texts": {
                "position_1": "Исходный текст позиции",
                "position_2": "",
            },
        }
        assert saved.metrics["diagnostic_trace"]["position_causality"][0]["excerpt"] == (
            "Причинная связь"
        )
        assert saved.flag_details == result["flag_details"]
        assert saved.generated_text == result["text"]
        assert request.status == RequestStatus.DRAFT_READY.value
        assert saved.status == "draft"
        admin_view = routes.get_interpretation(request.id, {"user": {"id": 1}}, db)
        assert admin_view["diagnostic_trace"]["position_causality"][0]["excerpt"] == (
            "Причинная связь"
        )


def test_stale_worker_cannot_complete_reclaimed_job(database):
    with database() as db:
        job = Job(
            type="propose_spread",
            payload={"request_id": 987654},
            status="running",
            attempts=2,
        )
        db.add(job)
        db.flush()

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                routes.complete_job(
                    job.id,
                    routes.CompleteJob(attempts=1, result={"spread": {}, "flags": []}),
                    db,
                )
            )

        assert exc_info.value.status_code == 409
        assert job.status == "running"


def test_saving_unchanged_draft_preserves_structured_telegram_html(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543222, first_name="Ирина")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Что важно учесть?",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        item = Interpretation(
            request_id=request.id,
            version=1,
            text="Сохранённый текст",
            telegram_html=["<b>Сохранённый текст</b>"],
            flag_details=[],
            flags=[],
        )
        db.add(item)
        db.flush()

        saved = routes.update_draft(
            request.id,
            routes.DraftUpdate(text="Сохранённый текст", edit_tags=["causal_overreach"]),
            {"user": {"id": 1}},
            db,
        )

        assert saved["saved"] is True
        assert item.telegram_html == ["<b>Сохранённый текст</b>"]
        assert item.edit_stats == {"edit_tags": ["causal_overreach"]}
        assert "question" not in item.edit_stats

        routes.update_draft(
            request.id,
            routes.DraftUpdate(text="Изменённый текст", edit_tags=["tone"]),
            {"user": {"id": 1}},
            db,
        )
        assert item.telegram_html is None
        assert item.edit_stats["edit_tags"] == ["tone"]


def test_sent_interpretation_cannot_be_modified_through_draft_endpoint(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543224, first_name="Анна")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.SENT.value,
            question="Что важно учесть?",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        item = Interpretation(
            request_id=request.id,
            version=1,
            status="sent",
            text="Уже отправленная трактовка.",
            structured={"positions": [{"position_id": "p1", "interpretation": "Исходное поле."}]},
            edit_stats={"edit_tags": []},
        )
        db.add(item)
        db.flush()

        with pytest.raises(HTTPException) as exc_info:
            routes.update_draft(
                request.id,
                routes.DraftUpdate(
                    text="Подменённый текст.",
                    edit_tags=["tone"],
                    structured={
                        "positions": [
                            {"position_id": "p1", "interpretation": "Подменённое поле."}
                        ]
                    },
                ),
                {"user": {"id": 1}},
                db,
            )

        assert exc_info.value.status_code == 409
        assert item.text == "Уже отправленная трактовка."
        assert item.structured["positions"][0]["interpretation"] == "Исходное поле."
        assert item.edit_stats == {"edit_tags": []}
        sent_view = routes.get_interpretation(request.id, {"user": {"id": 1}}, db)
        assert sent_view["status"] == "sent"
        with pytest.raises(HTTPException) as rewrite_error:
            routes.rewrite_draft_field(
                request.id,
                routes.RewriteFieldInput(field="position_p1", tag="categorical_claim"),
                {"user": {"id": 1}},
                db,
            )
        assert rewrite_error.value.status_code == 409


def test_worker_poll_fails_request_after_final_lease_expiry(database, monkeypatch):
    notified = []

    async def notify_failure(request_id, reason):
        notified.append((request_id, reason))

    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(worker_lease_seconds=60),
    )
    monkeypatch.setattr(routes, "notify_admin_failure", notify_failure)
    with database() as db:
        owner = User(telegram_id=543223, first_name="Ольга")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.INTERPRETING.value,
            question="Вопрос",
        )
        db.add(request)
        db.flush()
        job = Job(
            type="interpret",
            payload={"request_id": request.id},
            status="running",
            attempts=3,
            locked_at=datetime.now(UTC) - timedelta(minutes=5),
        )
        db.add(job)
        db.flush()

        result = asyncio.run(routes.next_job(db))
        db.refresh(request)
        db.refresh(job)

        assert result is None
        assert request.status == RequestStatus.FAILED.value
        assert job.status == "failed"
        assert notified and notified[0][0] == request.id


def test_manual_field_rewrite_returns_preview_without_saving_it(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    calls = []

    def fake_rewrite(field_text, tag, context, runtime):
        calls.append((field_text, tag, context, runtime))
        return "Предложенный осторожный вариант."

    monkeypatch.setattr(
        "app.services.structured_reading.rewrite_reading_field_by_tag", fake_rewrite
    )
    with database() as db:
        owner = User(telegram_id=543299, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Как понять отношения?",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        item = Interpretation(
            request_id=request.id,
            version=1,
            status="draft",
            text="**тезис** Исходное поле.",
            structured={
                "positions": [
                    {"position_id": "situation", "interpretation": "**тезис** Исходное поле."}
                ]
            },
            facts={
                "positions": [
                    {
                        "position_id": "situation",
                        "position_title": "Вы",
                        "meaning": "Проверенное значение",
                    }
                ]
            },
        )
        db.add(item)
        db.flush()
        result = routes.rewrite_draft_field(
            request.id,
            routes.RewriteFieldInput(field="position_situation", tag="categorical_claim"),
            {"user": {"id": 1}},
            db,
        )
        assert item.text == "**тезис** Исходное поле."
    assert len(calls) == 1
    assert calls[0][1] == "categorical_claim"
    assert calls[0][2]["question"] == "Как понять отношения?"
    assert result["before"] == "**тезис** Исходное поле."
    assert result["proposed"] == "Предложенный осторожный вариант."


def test_admin_interpretation_hides_non_predictive_diagnostic_flags(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543298, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(user_id=owner.id, question="Вопрос", deck="jane_austen")
        db.add(request)
        db.flush()
        db.add(
            Interpretation(
                request_id=request.id,
                version=1,
                text="Текст",
                metrics={
                    "diagnostic_trace": {
                        "position_causality": [{"position_id": "p1", "excerpt": "Причинность"}],
                        "synthesis_causality": [],
                        "repair_no_change": [],
                    }
                },
                flag_details=[
                    {"severity": "review", "code": "position_causality", "message": "Причинность"},
                    {"severity": "review", "code": "repair_no_change", "message": "Без изменений"},
                    {
                        "severity": "blocker",
                        "code": "wrong_card_meaning",
                        "message": "Ошибка значения",
                    },
                ],
            )
        )
        db.flush()
        result = routes.get_interpretation(request.id, {"user": {"id": 1}}, db)
    assert [flag["code"] for flag in result["flag_details"]] == ["wrong_card_meaning"]
    assert result["diagnostic_trace"]["position_causality"][0]["excerpt"] == (
        "Причинность"
    )


def test_accepting_rewrite_persists_only_updated_interpretation_field(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543297, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Вопрос",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        item = Interpretation(
            request_id=request.id,
            version=1,
            status="draft",
            text="**тезис** Исходное поле.",
            structured={
                "positions": [
                    {
                        "position_id": "situation",
                        "interpretation": "**тезис** Исходное поле.",
                        "card_id": "coins_lord",
                    }
                ]
            },
        )
        db.add(item)
        db.flush()
        routes.update_draft(
            request.id,
            routes.DraftUpdate(
                text="**тезис** Новый принятый вариант.",
                structured={
                    "positions": [
                        {
                            "position_id": "situation",
                            "interpretation": "**тезис** Новый принятый вариант.",
                            "card_id": "tampered",
                        }
                    ]
                },
            ),
            {"user": {"id": 1}},
            db,
        )
        assert (
            item.structured["positions"][0]["interpretation"] == "**тезис** Новый принятый вариант."
        )
        assert item.structured["positions"][0]["card_id"] == "coins_lord"


def test_update_draft_recomputes_person_state_flags_after_manual_edit(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543225, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Как понять отношение партнёра?",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        item = Interpretation(
            request_id=request.id,
            version=1,
            status="draft",
            text="Партнёр проявляет заботу.",
            structured={
                "positions": [
                    {
                        "position_id": "partner",
                        "interpretation": "Партнёр проявляет заботу.",
                        "position_fit": "fit",
                    }
                ]
            },
            facts={
                "positions": [
                    {
                        "position_id": "partner",
                        "position_title": "Партнёр",
                        "position_focus": "Партнёр. Его/её чувства и ожидания.",
                        "response_contract": "Дай прямой ответ о позиции партнёра.",
                        "meaning": "забота и доброта",
                        "keywords": ["забота", "доброта"],
                    }
                ]
            },
            flag_details=[
                {
                    "severity": "review",
                    "code": "person_state_qualification",
                    "where": "position_partner",
                    "detail": "Старая оговорка требуется.",
                    "message": "Старая оговорка требуется.",
                }
            ],
        )
        db.add(item)
        db.flush()

        routes.update_draft(
            request.id,
            routes.DraftUpdate(
                text="Карта может указывать на заботу одного из партнёров.",
                structured={
                    "positions": [
                        {
                            "position_id": "partner",
                            "interpretation": (
                                "Карта может указывать на заботу одного из партнёров."
                            ),
                        }
                    ]
                },
            ),
            {"user": {"id": 1}},
            db,
        )

        assert not any(
            flag["code"] == "person_state_qualification" for flag in item.flag_details
        )


def test_update_draft_adds_person_state_flag_when_manual_edit_removes_qualification(
    database, monkeypatch
):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543226, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Как понять отношение партнёра?",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        item = Interpretation(
            request_id=request.id,
            version=1,
            status="draft",
            text="Карта может указывать на заботу одного из партнёров.",
            structured={
                "positions": [
                    {
                        "position_id": "partner",
                        "interpretation": "Карта может указывать на заботу одного из партнёров.",
                        "position_fit": "fit",
                    }
                ]
            },
            facts={
                "positions": [
                    {
                        "position_id": "partner",
                        "position_title": "Партнёр",
                        "position_focus": "Партнёр. Его/её чувства и ожидания.",
                        "response_contract": "Дай прямой ответ о позиции партнёра.",
                        "meaning": "забота и доброта",
                        "keywords": ["забота", "доброта"],
                    }
                ]
            },
            flag_details=[],
        )
        db.add(item)
        db.flush()

        routes.update_draft(
            request.id,
            routes.DraftUpdate(
                text="Партнёр проявляет заботу и доброту.",
                structured={
                    "positions": [
                        {
                            "position_id": "partner",
                            "interpretation": "Партнёр проявляет заботу и доброту.",
                        }
                    ]
                },
            ),
            {"user": {"id": 1}},
            db,
        )

        assert any(
            flag["severity"] == "review" and flag["code"] == "person_state_qualification"
            for flag in item.flag_details
        )


def test_update_draft_recomputes_forecast_and_role_inversion_flags(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543227, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Что будет дальше?",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        item = Interpretation(
            request_id=request.id,
            version=1,
            status="draft",
            text="Вам мешает конфликт. В декабре желание исполнится.",
            structured={
                "positions": [
                    {
                        "position_id": "help",
                        "interpretation": "Вам мешает конфликт.",
                        "position_fit": "fit",
                    },
                    {
                        "position_id": "month_12",
                        "interpretation": "В декабре желание исполнится.",
                        "position_fit": "fit",
                    },
                ],
                "advice": "Доверьтесь прояснению истины, которое наступит естественным образом.",
            },
            facts={
                "positions": [
                    {
                        "position_id": "help",
                        "position_title": "Что помогает",
                        "position_focus": "Что помогает. Конкретный ресурс или поддержка.",
                    },
                    {
                        "position_id": "month_12",
                        "position_title": "Месяц 12",
                        "position_focus": "Декабрь в течение года.",
                    },
                ]
            },
            flag_details=[],
        )
        db.add(item)
        db.flush()

        routes.update_draft(
            request.id,
            routes.DraftUpdate(
                text="Вам мешает конфликт. В декабре желание исполнится.",
                structured={
                    "positions": [
                        {"position_id": "help", "interpretation": "Вам мешает конфликт."},
                        {
                            "position_id": "month_12",
                            "interpretation": "В декабре желание исполнится.",
                        },
                    ],
                    "advice": (
                        "Доверьтесь прояснению истины, которое наступит естественным образом."
                    ),
                },
            ),
            {"user": {"id": 1}},
            db,
        )

        codes = {flag["code"] for flag in item.flag_details}
        assert "position_contract_mismatch" in codes
        assert "forecast_certainty" in codes
        assert any(
            flag["code"] == "forecast_certainty" and flag["where"] == "advice"
            for flag in item.flag_details
        )


def test_full_text_edit_syncs_structured_fields_before_dynamic_validation(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543229, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Как понять отношение партнёра?",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        facts = {
            "positions": [
                {
                    "position_id": "partner",
                    "position_n": 1,
                    "position_title": "Партнёр",
                    "card_name": "Туз Чайных чашек",
                    "orientation": "upright",
                    "position_focus": "Партнёр. Его/её чувства и ожидания.",
                    "response_contract": "Дай осторожный ответ о возможном состоянии партнёра.",
                    "meaning": "забота и доброта",
                    "keywords": ["забота", "доброта"],
                    "art_line": "На карте: Джейн Беннет.",
                },
                {
                    "position_id": "future",
                    "position_n": 2,
                    "position_title": "Будущее",
                    "card_name": "Солнце",
                    "orientation": "upright",
                    "position_focus": "Будущее отношений.",
                    "response_contract": "Опиши возможную тенденцию без обещания.",
                    "meaning": "ясность и радость",
                    "keywords": ["ясность", "радость"],
                    "art_line": "",
                },
            ]
        }
        old_structured = {
            "positions": [
                {
                    "position_id": "partner",
                    "interpretation": "Карта может указывать на заботу.",
                    "position_fit": "fit",
                },
                {
                    "position_id": "future",
                    "interpretation": "Будущее может быть ясным.",
                    "position_fit": "fit",
                },
            ],
            "synthesis": "Возможны ясность и взаимопонимание.",
            "advice": "Дайте разговору развиваться постепенно.",
        }
        previous_text = (
            "Расклад «Два шага» — 2 карт\n\n"
            "1. Партнёр\nТуз Чайных чашек (прямая)\nКарта может указывать на заботу.\n"
            "На карте: Джейн Беннет.\n\n"
            "2. Будущее\nСолнце (прямая)\nБудущее может быть ясным.\n\n"
            "Общая картина\nВозможны ясность и взаимопонимание.\n\n"
            "Практический ориентир\nДайте разговору развиваться постепенно.\n\n"
            "Расклад — повод для размышления, а не прогноз."
        )
        item = Interpretation(
            request_id=request.id,
            version=1,
            status="draft",
            text=previous_text,
            structured=old_structured,
            facts=facts,
            flag_details=[],
        )
        db.add(item)
        db.flush()

        edited_text = (
            "Расклад «Два шага» — 2 карт\n\n"
            "1. Партнёр\nТуз Чайных чашек (прямая)\nПартнёр испытывает глубокую любовь.\n"
            "2. Будущее\nСолнце (прямая)\nЖелание обязательно исполнится.\n\n"
            "Общая картина\nИстина скоро откроется.\n\n"
            "Практический ориентир\nИстина обязательно откроется.\n\n"
            "Расклад — повод для размышления, а не прогноз."
        )
        routes.update_draft(
            request.id,
            routes.DraftUpdate(text=edited_text, structured=old_structured),
            {"user": {"id": 1}},
            db,
        )

        saved_positions = {
            entry["position_id"]: entry["interpretation"]
            for entry in item.structured["positions"]
        }
        assert saved_positions["partner"] == "Партнёр испытывает глубокую любовь."
        assert saved_positions["future"] == "Желание обязательно исполнится."
        assert {
            entry["position_id"]: entry["position_fit"] for entry in item.structured["positions"]
        }["future"] == "unclear"
        assert item.structured["synthesis"] == "Истина скоро откроется."
        assert item.structured["advice"] == "Истина обязательно откроется."
        flags = {(flag["code"], flag["where"]) for flag in item.flag_details}
        assert ("person_state_qualification", "position_partner") in flags
        assert ("position_alignment", "positions") in flags
        assert ("forecast_certainty", "position_future") in flags
        assert ("forecast_certainty", "synthesis") in flags
        assert ("forecast_certainty", "advice") in flags

        persisted_text = item.text
        malformed_text = edited_text.replace("1. Партнёр", "Партнёр", 1)
        with pytest.raises(HTTPException) as malformed_error:
            routes.update_draft(
                request.id,
                routes.DraftUpdate(text=malformed_text, structured=item.structured),
                {"user": {"id": 1}},
                db,
            )
        assert malformed_error.value.status_code == 422
        assert item.text == persisted_text

        mismatched_structured = {
            **item.structured,
            "synthesis": "Текст, которого нет в общем выводе.",
        }
        with pytest.raises(HTTPException) as mismatch_error:
            routes.update_draft(
                request.id,
                routes.DraftUpdate(text=edited_text, structured=mismatched_structured),
                {"user": {"id": 1}},
                db,
            )
        assert mismatch_error.value.status_code == 422
        assert item.text == persisted_text

        causal_text = edited_text.replace(
            "Общая картина\nИстина скоро откроется.",
            "Общая картина\nПрошлое с разладом привело к нынешней задержке планов.",
            1,
        )
        routes.update_draft(
            request.id,
            routes.DraftUpdate(text=causal_text, structured=item.structured),
            {"user": {"id": 1}},
            db,
        )
        assert any(
            flag["code"] == "synthesis_causal_overreach"
            and flag["where"] == "synthesis"
            and flag["severity"] == "blocker"
            for flag in item.flag_details
        )

        contaminated_text = causal_text.replace(
            "Истина обязательно откроется.", "Лучше直面 конкретные препятствия.", 1
        )
        routes.update_draft(
            request.id,
            routes.DraftUpdate(text=contaminated_text, structured=item.structured),
            {"user": {"id": 1}},
            db,
        )
        assert item.structured["advice"] == "Лучше直面 конкретные препятствия."
        assert any(
            flag["code"] == "foreign_script_contamination"
            and flag["where"] == "advice"
            and flag["severity"] == "blocker"
            for flag in item.flag_details
        )


def test_update_draft_preserves_dynamic_flags_when_validation_facts_are_missing(
    database, monkeypatch
):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543228, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            status=RequestStatus.DRAFT_READY.value,
            question="Вопрос",
            deck="jane_austen",
        )
        db.add(request)
        db.flush()
        dynamic_flags = [
            {
                "severity": "review",
                "code": "person_state_qualification",
                "where": "position_partner",
                "detail": "Нужна оговорка.",
                "message": "Нужна оговорка.",
            },
            {
                "severity": "blocker",
                "code": "position_contract_mismatch",
                "where": "position_help",
                "detail": "Инверсия роли.",
                "message": "Инверсия роли.",
            },
        ]
        item = Interpretation(
            request_id=request.id,
            version=1,
            status="draft",
            text="Исходный текст.",
            structured={"positions": [{"position_id": "p1", "interpretation": "Исходный текст."}]},
            facts={"positions": []},
            flag_details=dynamic_flags,
        )
        db.add(item)
        db.flush()

        routes.update_draft(
            request.id,
            routes.DraftUpdate(text="Немного исправленный текст."),
            {"user": {"id": 1}},
            db,
        )

        assert {flag["code"] for flag in item.flag_details} >= {
            "person_state_qualification",
            "position_contract_mismatch",
        }
