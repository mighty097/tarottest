import hashlib
import hmac
import json

import pytest

from app.core.security import validate_init_data


def signed(token: str, user: object, auth_date: int) -> str:
    from urllib.parse import urlencode

    values = {"auth_date": str(auth_date), "user": json.dumps(user, separators=(",", ":"))}
    check = "\n".join(f"{k}={v}" for k, v in sorted(values.items()))
    secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
    values["hash"] = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    return urlencode(values)


def test_init_data_signature_and_age():
    token = "123:secret"
    data = signed(token, {"id": 42, "first_name": "Test"}, 1000)
    assert validate_init_data(data, token, max_age=60, now=1010)["user"]["id"] == 42
    with pytest.raises(ValueError):
        validate_init_data(data, token + "x", max_age=60, now=1010)
    with pytest.raises(ValueError):
        validate_init_data(data, token, max_age=60, now=2000)


def test_init_data_rejects_non_object_user():
    token = "123:secret"
    data = signed(token, ["not", "a", "user"], 1000)
    with pytest.raises(ValueError):
        validate_init_data(data, token, max_age=60, now=1010)
