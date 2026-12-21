import hashlib
import hmac
import json
import time
from urllib.parse import parse_qsl

from fastapi import Header, HTTPException

from app.core.config import get_settings


def validate_init_data(
    init_data: str, bot_token: str, max_age: int = 86400, now: int | None = None
) -> dict:
    values = dict(parse_qsl(init_data, keep_blank_values=True, strict_parsing=True))
    supplied_hash = values.pop("hash", None)
    values.pop("signature", None)
    if not supplied_hash:
        raise ValueError("Отсутствует hash Telegram initData")
    check = "\n".join(f"{key}={value}" for key, value in sorted(values.items()))
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    expected = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, supplied_hash):
        raise ValueError("Неверная подпись Telegram initData")
    auth_date = int(values.get("auth_date", "0"))
    current = int(time.time()) if now is None else now
    if auth_date > current + 30 or current - auth_date > max_age:
        raise ValueError("Telegram initData просрочен")
    user = json.loads(values["user"])
    if not isinstance(user, dict) or type(user.get("id")) is not int:
        raise ValueError("Некорректный Telegram user id")
    return {**values, "user": user}


async def worker_auth(authorization: str | None = Header(default=None)) -> None:
    settings = get_settings()
    token = authorization.removeprefix("Bearer ") if authorization else ""
    if not settings.worker_token or not hmac.compare_digest(token, settings.worker_token):
        raise HTTPException(status_code=401, detail="Worker authentication failed")
