from collections.abc import Generator

from fastapi import Header, HTTPException
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import validate_init_data
from app.db import SessionLocal


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def current_user(x_telegram_init_data: str | None = Header(default=None)) -> dict:
    settings = get_settings()
    if not x_telegram_init_data or not settings.bot_token:
        raise HTTPException(401, "Telegram authorization required")
    try:
        return validate_init_data(
            x_telegram_init_data, settings.bot_token, settings.init_data_max_age_seconds
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(401, str(exc)) from exc


def require_admin(user: dict) -> None:
    if user["user"]["id"] not in get_settings().admins:
        raise HTTPException(403, "Admin only")
