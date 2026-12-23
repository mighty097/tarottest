from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from app.api import routes
from app.api.deps import current_user
from app.api.routes import _is_local_lab_request


def _request(client_host: str, headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/lab/available",
            "query_string": b"",
            "headers": [(key.lower().encode(), value.encode()) for key, value in headers.items()],
            "client": (client_host, 43210),
            "server": ("127.0.0.1", 8000),
            "scheme": "http",
        }
    )


def test_local_admin_access_requires_enabled_flag_header_and_loopback(monkeypatch):
    monkeypatch.setattr(
        "app.api.deps.get_settings",
        lambda: SimpleNamespace(local_admin_enabled=True, admins={579013086}, bot_token=""),
    )
    scope = _request(
        "127.0.0.1",
        {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000", "x-local-admin": "1"},
    ).scope
    scope["path"] = "/api/admin/requests"
    user = current_user(Request(scope), x_telegram_init_data=None, x_local_admin="1")
    assert user["user"]["id"] == 579013086


def test_local_admin_access_rejects_external_origin(monkeypatch):
    monkeypatch.setattr(
        "app.api.deps.get_settings",
        lambda: SimpleNamespace(local_admin_enabled=True, admins={579013086}, bot_token=""),
    )
    request = _request(
        "127.0.0.1",
        {"host": "127.0.0.1:8000", "origin": "https://evil.example", "x-local-admin": "1"},
    )
    request.scope["path"] = "/api/admin/requests"
    with pytest.raises(HTTPException) as exc:
        current_user(request, x_telegram_init_data=None, x_local_admin="1")
    assert exc.value.status_code == 401


def test_local_admin_header_does_not_authorize_client_endpoints(monkeypatch):
    monkeypatch.setattr(
        "app.api.deps.get_settings",
        lambda: SimpleNamespace(local_admin_enabled=True, admins={579013086}, bot_token=""),
    )
    request = _request(
        "127.0.0.1",
        {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000", "x-local-admin": "1"},
    )
    request.scope["path"] = "/api/requests"
    with pytest.raises(HTTPException) as exc:
        current_user(request, x_telegram_init_data=None, x_local_admin="1")
    assert exc.value.status_code == 401


def test_local_admin_can_load_card_catalog_from_loopback_admin_panel(monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            local_admin_enabled=True,
            admins={579013086},
            bot_token="",
            lab_local_test_mode=False,
        ),
    )
    request = _request(
        "127.0.0.1",
        {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000", "x-local-admin": "1"},
    )

    user = routes.lab_user(request, x_telegram_init_data=None, x_local_admin="1")

    assert user["user"]["id"] == 579013086


def test_local_admin_header_cannot_load_card_catalog_from_external_origin(monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(
            local_admin_enabled=True,
            admins={579013086},
            bot_token="",
            lab_local_test_mode=False,
        ),
    )
    request = _request(
        "127.0.0.1",
        {"host": "127.0.0.1:8000", "origin": "https://mighty097.github.io", "x-local-admin": "1"},
    )

    with pytest.raises(HTTPException) as exc:
        routes.lab_user(request, x_telegram_init_data=None, x_local_admin="1")

    assert exc.value.status_code == 401


def test_direct_loopback_request_is_local():
    request = _request(
        "127.0.0.1",
        {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"},
    )
    assert _is_local_lab_request(request)


def test_tunnel_host_is_not_treated_as_local_even_when_proxy_connects_from_loopback():
    request = _request(
        "127.0.0.1",
        {
            "host": "tarot.example.net",
            "x-forwarded-for": "203.0.113.12",
            "x-forwarded-host": "tarot.example.net",
        },
    )
    assert not _is_local_lab_request(request)


def test_forwarded_headers_block_local_lab_bypass():
    request = _request(
        "127.0.0.1",
        {"host": "localhost:8000", "forwarded": "for=203.0.113.12;host=example.net"},
    )
    assert not _is_local_lab_request(request)


def test_cloudflare_connecting_ip_blocks_local_lab_bypass():
    request = _request(
        "127.0.0.1",
        {"host": "localhost:8000", "cf-connecting-ip": "203.0.113.12"},
    )
    assert not _is_local_lab_request(request)


def test_present_but_empty_forwarding_header_still_blocks_local_bypass():
    request = _request("127.0.0.1", {"host": "localhost:8000", "x-forwarded-for": ""})
    assert not _is_local_lab_request(request)


def test_remote_client_is_never_local_even_with_loopback_host_header():
    request = _request("203.0.113.12", {"host": "localhost:8000"})
    assert not _is_local_lab_request(request)


def test_tunneled_request_cannot_use_local_lab_bypass(monkeypatch):
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: SimpleNamespace(lab_local_test_mode=True, bot_token=""),
    )
    request = _request(
        "127.0.0.1",
        {"host": "tarot.example.net", "x-forwarded-for": "203.0.113.12"},
    )
    with pytest.raises(HTTPException) as exc:
        routes.lab_user(request)
    assert exc.value.status_code == 401
