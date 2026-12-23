import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api import routes
from app.core.states import RequestStatus
from app.db import Draw, Job, TarotRequest, User


@pytest.mark.parametrize(
    "question",
    [
        "Мне очень тяжело, не вижу, зачем всё это",
        "Мне очень тяжело в последнее время, не вижу, зачем всё это. Что скажут карты?",
    ],
)
def test_sensitive_question_is_held_for_personal_review_without_queuing_reading(
    database, monkeypatch, question
):
    sent_to_client = []
    sent_to_admin = []

    async def notify_admin(*args, **kwargs):
        sent_to_admin.append((args, kwargs))

    async def send_client(telegram_id, text, **kwargs):
        sent_to_client.append((telegram_id, text))

    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            invite_code="",
            invite_only=False,
            whitelist=set(),
            admins=set(),
            default_deck="jane_austen",
        ),
    )
    monkeypatch.setattr(routes, "notify_new_request", notify_admin)
    monkeypatch.setattr(routes, "send_client_message", send_client)

    with database() as db:
        result = asyncio.run(
            routes.create_request(
                routes.NewRequest(question=question),
                {"user": {"id": 123456, "first_name": "Тест", "username": None}},
                db,
            )
        )
        request = db.get(TarotRequest, result["id"])

        assert result["requires_attention"] is True
        assert request.status == RequestStatus.SENSITIVE_REVIEW.value
        assert request.sensitive_flag is True
        assert request.sensitive_reviewed is False
        assert db.query(Job).count() == 0
        assert sent_to_admin[0][1]["priority"] is True
        assert "передано ведущему лично" in sent_to_client[0][1]


def test_sensitive_request_requires_explicit_admin_review_before_cards(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=987654, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="Мне очень тяжело",
            sensitive_flag=True,
            sensitive_reviewed=False,
            status=RequestStatus.SPREAD_READY.value,
            spread_json={"positions": [{"n": 1, "title": "Ситуация", "meaning": "Сейчас"}]},
        )
        db.add(request)
        db.flush()

        with pytest.raises(HTTPException) as exc:
            routes.save_cards(
                request.id,
                [routes.DrawInput(position_n=1, card_id="candles_01")],
                {"user": {"id": 1}},
                db,
            )
        assert exc.value.status_code == 409

        routes.mark_sensitive_reviewed(request.id, {"user": {"id": 1}}, db)
        assert request.sensitive_reviewed is True


def test_admin_can_correct_cards_after_initial_save(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(enable_reversals=False),
    )
    monkeypatch.setattr(
        routes,
        "catalog",
        lambda _deck: ([{"id": "candles_01"}, {"id": "coins_01"}], [], {}),
    )
    with database() as db:
        owner = User(telegram_id=987655, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status=RequestStatus.CARDS_PENDING.value,
            spread_json={"positions": [{"n": 1, "title": "Ситуация", "meaning": "Сейчас"}]},
        )
        db.add(request)
        db.flush()
        db.add(Draw(request_id=request.id, position_n=1, card_id="candles_01", reversed=False))
        db.commit()

        result = routes.save_cards(
            request.id,
            [routes.DrawInput(position_n=1, card_id="coins_01")],
            {"user": {"id": 1}},
            db,
        )

        saved = db.query(Draw).filter_by(request_id=request.id).one()
        assert result["status"] == RequestStatus.CARDS_PENDING.value
        assert saved.card_id == "coins_01"


def test_admin_can_correct_cards_after_a_draft_and_requeue_interpretation(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(enable_reversals=False),
    )
    monkeypatch.setattr(
        routes,
        "catalog",
        lambda _deck: ([{"id": "candles_01"}, {"id": "coins_01"}], [], {}),
    )
    with database() as db:
        owner = User(telegram_id=987656, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status=RequestStatus.DRAFT_READY.value,
            spread_json={"positions": [{"n": 1, "title": "Ситуация", "meaning": "Сейчас"}]},
        )
        db.add(request)
        db.flush()
        db.add(Draw(request_id=request.id, position_n=1, card_id="candles_01", reversed=False))
        db.commit()

        result = routes.save_cards(
            request.id,
            [routes.DrawInput(position_n=1, card_id="coins_01")],
            {"user": {"id": 1}},
            db,
        )

        saved = db.query(Draw).filter_by(request_id=request.id).one()
        assert result["status"] == RequestStatus.CARDS_PENDING.value
        assert request.status == RequestStatus.CARDS_PENDING.value
        assert saved.card_id == "coins_01"


def test_invite_only_is_disabled_for_public_request_intake(database, monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            invite_code="private-invite",
            invite_only=False,
            whitelist=set(),
            admins={42},
            default_deck="jane_austen",
        ),
    )

    sent = []

    async def notify_admin(*args, **kwargs):
        sent.append(args)

    async def send_client(*args, **kwargs):
        return None

    monkeypatch.setattr(routes, "notify_new_request", notify_admin)
    monkeypatch.setattr(routes, "send_client_message", send_client)
    with database() as db:
        asyncio.run(
            routes.create_request(
                routes.NewRequest(question="Вопрос"),
                {"user": {"id": 123456, "first_name": "Тест", "username": None}},
                db,
            )
        )

        assert db.query(TarotRequest).count() == 1
        assert sent


def test_user_can_submit_more_than_five_requests_in_a_day(database, monkeypatch):
    sent = []

    async def notify_admin(*args, **kwargs):
        sent.append(args)

    async def send_client(*args, **kwargs):
        return None

    monkeypatch.setattr(routes, "notify_new_request", notify_admin)
    monkeypatch.setattr(routes, "send_client_message", send_client)
    user = {"user": {"id": 654321, "first_name": "Тест", "username": None}}

    with database() as db:
        results = [
            asyncio.run(
                routes.create_request(
                    routes.NewRequest(question=f"Отдельный вопрос номер {index}"), user, db
                )
            )
            for index in range(1, 8)
        ]

        assert len({item["id"] for item in results}) == 7
        assert db.query(TarotRequest).count() == 7
        assert len(sent) == 7


def test_blocked_client_cannot_submit_new_request(database, monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            invite_code="",
            invite_only=False,
            whitelist=set(),
            admins={42},
            default_deck="jane_austen",
        ),
    )
    async def unused(*args, **kwargs):
        raise AssertionError("blocked client must be rejected before notification")

    monkeypatch.setattr(routes, "notify_new_request", unused)
    with database() as db:
        db.add(User(telegram_id=123456, first_name="Тест", is_blocked=True))
        db.commit()
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                routes.create_request(
                    routes.NewRequest(question="Вопрос"),
                    {"user": {"id": 123456, "first_name": "Тест", "username": None}},
                    db,
                )
            )
    assert exc_info.value.status_code == 403
    assert "ограничен" in exc_info.value.detail


def test_admin_can_block_and_unblock_client(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(admins={42}),
    )
    with database() as db:
        owner = User(telegram_id=123456, first_name="Тест")
        db.add(owner)
        db.commit()
        blocked = routes.block_client(123456, {"user": {"id": 42}}, db)
        assert blocked["is_blocked"] is True
        assert owner.is_blocked is True
        unblocked = routes.unblock_client(123456, {"user": {"id": 42}}, db)
        assert unblocked["is_blocked"] is False
        assert owner.is_blocked is False


def test_admin_cannot_block_another_admin(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    monkeypatch.setattr(routes, "get_settings", lambda: SimpleNamespace(admins={42, 123456}))
    with database() as db, pytest.raises(HTTPException) as exc_info:
        routes.block_client(123456, {"user": {"id": 42}}, db)
    assert exc_info.value.status_code == 409


def test_period_spread_requires_and_persists_timeframe(database, monkeypatch):
    sent_to_admin = []

    async def notify_admin(*args, **kwargs):
        sent_to_admin.append((args, kwargs))

    async def send_client(*args, **kwargs):
        return None

    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            invite_code="",
            invite_only=False,
            whitelist=set(),
            admins=set(),
            default_deck="jane_austen",
        ),
    )
    monkeypatch.setattr(routes, "notify_new_request", notify_admin)
    monkeypatch.setattr(routes, "send_client_message", send_client)

    with database() as db:
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                routes.create_request(
                    routes.NewRequest(spread_id="what_will_happen_period_6", deck="jane_austen"),
                    {"user": {"id": 234567, "first_name": "Тест", "username": None}},
                    db,
                )
            )
        assert exc_info.value.status_code == 422
        assert "срок" in exc_info.value.detail

        result = asyncio.run(
            routes.create_request(
                routes.NewRequest(
                    spread_id="what_will_happen_period_6",
                    deck="another_deck",
                    timeframe="ближайшая неделя",
                ),
                {"user": {"id": 234567, "first_name": "Тест", "username": None}},
                db,
            )
        )
        request = db.get(TarotRequest, result["id"])
        assert request.deck == "jane_austen"
        assert request.spread_json["timeframe"] == "ближайшая неделя"
        assert len(request.spread_json["positions"]) == 6
        assert "ближайшая неделя" in sent_to_admin[-1][0][3]


def test_request_intake_has_no_daily_cap(database, monkeypatch):
    sent = []

    async def notify_admin(*args, **kwargs):
        sent.append(args)

    async def send_client(*args, **kwargs):
        return None

    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            invite_code="",
            invite_only=False,
            whitelist=set(),
            admins=set(),
            default_deck="jane_austen",
        ),
    )
    monkeypatch.setattr(routes, "notify_new_request", notify_admin)
    monkeypatch.setattr(routes, "send_client_message", send_client)

    with database() as db:
        results = [
            asyncio.run(
                routes.create_request(
                    routes.NewRequest(question=f"Отдельный тестовый вопрос №{index}"),
                    {"user": {"id": 345678, "first_name": "Тест", "username": None}},
                    db,
                )
            )
            for index in range(1, 9)
        ]
        assert len({item["id"] for item in results}) == 8
        assert db.query(TarotRequest).count() == 8
        assert len(sent) == 8


