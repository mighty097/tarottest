#!/usr/bin/env python3
"""Full local workflow smoke test. Uses a temporary SQLite DB and mocked Telegram/LLM."""

import hashlib
import hmac
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.update(
    {
        "BOT_TOKEN": "123456:test-token",
        "ADMIN_IDS": "42",
        "WORKER_TOKEN": "smoke-worker-token",
        "INVITE_ONLY": "0",
        "MOCK_LLM": "1",
        # The global engine is intentionally in-memory; the workflow below uses its own temp DB.
        "DATABASE_URL": "sqlite:///:memory:",
    }
)

from aiogram.types import InlineKeyboardMarkup
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.api.routes as routes
from app.api.deps import get_db
from app.core.config import get_settings
from app.db import Base
from app.main import app
from app.services.catalog import catalog


def init_data(user_id: int, first_name: str) -> str:
    token = os.environ["BOT_TOKEN"]
    fields = {
        "auth_date": str(int(time.time())),
        "user": json.dumps({"id": user_id, "first_name": first_name}, separators=(",", ":")),
    }
    check = "\n".join(f"{key}={value}" for key, value in sorted(fields.items()))
    secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
    fields["hash"] = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    return urlencode(fields)


def main() -> None:
    get_settings.cache_clear()
    handle, path = tempfile.mkstemp(suffix=".sqlite3")
    os.close(handle)
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    sent: list[tuple[int, str]] = []
    notifications: list[tuple[int, str]] = []

    async def no_admin_notification(
        request_id: int,
        first_name: str,
        question: str,
        title: str,
        priority: bool = False,
    ):
        notifications.append((request_id, title))

    async def capture_send(
        telegram_id: int,
        text: str,
        *,
        html_chunks: list[str] | None = None,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        sent.append((telegram_id, "\n\n".join(html_chunks) if html_chunks else text))

    routes.notify_new_request = no_admin_notification
    routes.send_client_message = capture_send
    app.dependency_overrides[get_db] = override_db
    app.state.disable_retention = True
    admin_headers = {"X-Telegram-Init-Data": init_data(42, "Tarot admin")}
    client_headers = {"X-Telegram-Init-Data": init_data(100, "Client")}
    worker_headers = {"Authorization": "Bearer smoke-worker-token"}
    try:
        with TestClient(app) as client:
            created = client.post(
                "/api/requests",
                headers=client_headers,
                json={"question": "На что обратить внимание в новой работе?", "topic": "работа"},
            )
            assert created.status_code == 200, created.text
            request_id = created.json()["id"]
            assert created.json()["status"] == "spread_pending"
            assert notifications and notifications[-1][0] == request_id
            assert sent and sent[-1][0] == 100
            proposal_job = client.get("/api/worker/jobs", headers=worker_headers).json()
            assert proposal_job["type"] == "propose_spread"
            spread, flags = __import__(
                "app.worker.engine", fromlist=["propose_spread"]
            ).propose_spread(proposal_job["payload"]["question"], proposal_job["payload"]["topic"])
            completed = client.post(
                f"/api/worker/jobs/{proposal_job['id']}/complete",
                headers=worker_headers,
                json={
                    "attempts": proposal_job["attempts"],
                    "result": {"spread": spread, "flags": flags},
                },
            )
            assert completed.status_code == 200, completed.text
            admin_settings = client.get("/api/admin/settings", headers=admin_headers)
            assert admin_settings.status_code == 200, admin_settings.text
            assert admin_settings.json()["auto_send"] is False
            saved_settings = client.put(
                "/api/admin/settings",
                headers=admin_headers,
                json={**admin_settings.json(), "temperature": 0.6},
            )
            assert saved_settings.status_code == 200, saved_settings.text
            admin_rows = client.get("/api/admin/requests", headers=admin_headers)
            assert admin_rows.status_code == 200, admin_rows.text
            selected_spread = admin_rows.json()[0]["spread"]
            approved = client.put(
                f"/api/admin/requests/{request_id}/spread",
                headers=admin_headers,
                json=selected_spread,
            )
            assert approved.status_code == 200, approved.text
            cards = catalog()[0][: len(selected_spread["positions"])]
            draw_payload = [
                {"position_n": index, "card_id": card["id"], "reversed": False}
                for index, card in enumerate(cards, start=1)
            ]
            saved = client.put(
                f"/api/admin/requests/{request_id}/cards",
                headers=admin_headers,
                json=draw_payload,
            )
            assert saved.status_code == 200, saved.text
            started = client.post(
                f"/api/admin/requests/{request_id}/interpret", headers=admin_headers
            )
            assert started.status_code == 200, started.text
            interpret_job = client.get("/api/worker/jobs", headers=worker_headers).json()
            from app.worker.engine import interpret

            draft, model, warnings = interpret(interpret_job["payload"], mock=True)
            completed = client.post(
                f"/api/worker/jobs/{interpret_job['id']}/complete",
                headers=worker_headers,
                json={
                    "attempts": interpret_job["attempts"],
                    "result": {"text": draft, "model": model, "flags": warnings},
                },
            )
            assert completed.status_code == 200, completed.text
            review = client.get(
                f"/api/admin/requests/{request_id}/interpretation", headers=admin_headers
            )
            assert review.status_code == 200, review.text
            regenerated = client.post(
                f"/api/admin/requests/{request_id}/regenerate",
                headers=admin_headers,
                json={"hint": "Сделай практический совет короче"},
            )
            assert regenerated.status_code == 200, regenerated.text
            retry_job = client.get("/api/worker/jobs", headers=worker_headers).json()
            retry_draft, retry_model, retry_flags = interpret(retry_job["payload"], mock=True)
            completed = client.post(
                f"/api/worker/jobs/{retry_job['id']}/complete",
                headers=worker_headers,
                json={
                    "attempts": retry_job["attempts"],
                    "result": {
                        "text": retry_draft,
                        "model": retry_model,
                        "flags": retry_flags,
                    },
                },
            )
            assert completed.status_code == 200, completed.text
            review = client.get(
                f"/api/admin/requests/{request_id}/interpretation", headers=admin_headers
            )
            assert review.status_code == 200 and review.json()["version"] == 2, review.text
            delivery = client.post(f"/api/admin/requests/{request_id}/send", headers=admin_headers)
            assert delivery.status_code == 200, delivery.text
            received = client.get(
                f"/api/requests/{request_id}/interpretation", headers=client_headers
            )
            assert received.status_code == 200, received.text
            assert sent and sent[-1][0] == 100
            assert "Расклад — повод для размышления" in received.json()["text"]
            existing = client.post(
                "/api/requests",
                headers=client_headers,
                json={"spread_id": "one_card"},
            )
            assert existing.status_code == 200, existing.text
            assert existing.json()["status"] == "spread_ready"
            crisis = client.post(
                "/api/requests",
                headers=client_headers,
                json={"question": "Я не хочу жить"},
            )
            assert crisis.status_code == 200, crisis.text
            assert crisis.json()["requires_attention"] is True
            assert crisis.json()["status"] == "sensitive_review"
            assert "передано ведущему лично" in sent[-1][1]
            assert client.get("/api/worker/jobs", headers=worker_headers).json() is None
            deleted = client.delete("/api/me", headers=client_headers)
            assert deleted.status_code == 200, deleted.text
            assert client.get("/api/requests", headers=client_headers).json() == []
            print(
                "E2E OK: request -> proposal -> cards -> mock interpretation -> "
                "admin send -> client result"
            )
    finally:
        app.dependency_overrides.clear()
        app.state.disable_retention = False
        engine.dispose()
        os.unlink(path)


if __name__ == "__main__":
    main()
