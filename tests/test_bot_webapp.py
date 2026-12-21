import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from aiogram.types import Chat, Message, WebAppData
from aiogram.types import User as TelegramUser

import app.api.routes as routes
import bot.main as bot_main
from app.core.states import RequestStatus
from app.db import Feedback, TarotRequest, User


def test_web_app_payload_is_bound_to_telegram_sender(monkeypatch):
    captured: dict[str, Any] = {}
    database = object()

    class SessionContext:
        def __enter__(self):
            return database

        def __exit__(self, *_args):
            return None

    async def create_request(body, user, db):
        captured.update(body=body, user=user, db=db)
        return {"id": 71, "status": "new"}

    monkeypatch.setattr(bot_main, "SessionLocal", SessionContext)
    monkeypatch.setattr(routes, "create_request", create_request)
    message = Message(
        message_id=1,
        date=datetime.now(UTC),
        chat=Chat(id=123456, type="private"),
        from_user=TelegramUser(id=987654, is_bot=False, first_name="Клиент"),
        web_app_data=WebAppData(
            data=json.dumps(
                {
                    "type": "new_request",
                    "question": "На что обратить внимание?",
                    "topic": "работа",
                    "spread_id": "three_ppf",
                    "deck": "jane_austen",
                    "timeframe": "ближайшая неделя",
                }
            ),
            button_text="Открыть расклад",
        ),
    )

    asyncio.run(bot_main.receive_web_app_data(message))

    assert captured["body"].question == "На что обратить внимание?"
    assert captured["body"].spread_id == "three_ppf"
    assert captured["body"].timeframe == "ближайшая неделя"
    assert captured["user"]["user"]["id"] == 987654
    assert captured["db"] is database


def test_feedback_callback_updates_only_the_request_owner(database, monkeypatch):
    monkeypatch.setattr(bot_main, "SessionLocal", database)
    with database() as db:
        owner = User(telegram_id=222333, first_name="Клиент")
        db.add(owner)
        db.flush()
        request = TarotRequest(user_id=owner.id, status=RequestStatus.SENT.value, question="Вопрос")
        db.add(request)
        db.commit()
        request_id = request.id

    answers = []

    async def answer(text, **kwargs):
        answers.append((text, kwargs))

    callback = SimpleNamespace(
        from_user=SimpleNamespace(id=222333),
        data=f"feedback:{request_id}:matched",
        message=None,
        answer=answer,
    )
    asyncio.run(bot_main.save_feedback(callback))
    with database() as db:
        saved = db.query(Feedback).filter_by(request_id=request_id).one()
        assert saved.user_id == db.query(User).filter_by(telegram_id=222333).one().id
        assert saved.rating == "matched"

    callback.data = f"feedback:{request_id}:not_matched"
    asyncio.run(bot_main.save_feedback(callback))
    with database() as db:
        saved = db.query(Feedback).filter_by(request_id=request_id).one()
        assert saved.rating == "not_matched"

    callback.from_user = SimpleNamespace(id=999888)
    asyncio.run(bot_main.save_feedback(callback))
    assert answers[-1][1]["show_alert"] is True
    with database() as db:
        assert db.query(Feedback).filter_by(request_id=request_id).count() == 1
