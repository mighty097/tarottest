import ipaddress
from collections.abc import Generator
from urllib.parse import urlsplit

from fastapi import Header, HTTPException, Request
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


def _is_trusted_loopback_request(request: Request) -> bool:
    client_host = request.client.host if request.client else ""
    try:
        if not ipaddress.ip_address(client_host).is_loopback:
            return False
    except ValueError:
        return False
    if any(
        header in request.headers
        for header in (
            "forwarded",
            "x-forwarded-for",
            "x-forwarded-host",
            "x-forwarded-proto",
            "x-real-ip",
            "cf-connecting-ip",
        )
    ):
        return False

    def loopback_host(value: str | None) -> bool:
        if not value:
            return False
        host = value.strip().lower()
        if host.startswith("["):
            host = host[1:].split("]", 1)[0]
        else:
            host = host.split(":", 1)[0]
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    if not loopback_host(request.headers.get("host")):
        return False
    origin = request.headers.get("origin")
    if origin and not loopback_host(urlsplit(origin).hostname):
        return False
    referer = request.headers.get("referer")
    if referer and not loopback_host(urlsplit(referer).hostname):
        return False
    return True


def current_user(
    request: Request,
    x_telegram_init_data: str | None = Header(default=None),
    x_local_admin: str | None = Header(default=None),
) -> dict:
    settings = get_settings()
    if (
        settings.local_admin_enabled
        and request.url.path.startswith("/api/admin/")
        and x_local_admin == "1"
        and _is_trusted_loopback_request(request)
        and settings.admins
    ):
        admin_id = min(settings.admins)
        return {"user": {"id": admin_id, "first_name": "Local admin"}}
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
