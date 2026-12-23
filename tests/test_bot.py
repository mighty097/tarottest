import asyncio

import bot.telegram as telegram
from bot.main import start_keyboard
from bot.telegram import feedback_keyboard, split_telegram_text


def test_telegram_chunks_preserve_text_and_limit():
    source = ("Первый абзац.\n\n" + "слово " * 1200).strip()
    chunks = split_telegram_text(source, limit=1000)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert "Первый абзац." in chunks[0]
    assert "слово" in "".join(chunks)


def test_long_single_word_is_split():
    chunks = split_telegram_text("x" * 250, limit=100)
    assert [len(chunk) for chunk in chunks] == [100, 100, 50]


def test_feedback_keyboard_has_three_explicit_self_report_options():
    keyboard = feedback_keyboard(123)
    assert [button.callback_data for button in keyboard.inline_keyboard[0]] == [
        "feedback:123:matched",
        "feedback:123:partially",
        "feedback:123:not_matched",
    ]


def test_new_request_notification_uses_authenticated_admin_webapp_button(monkeypatch):
    from types import SimpleNamespace

    sent = []

    class Session:
        async def close(self):
            return None

    class FakeBot:
        session = Session()

        async def send_message(self, chat_id, text, **kwargs):
            sent.append((chat_id, text, kwargs))

    monkeypatch.setattr(
        telegram,
        "get_settings",
        lambda: SimpleNamespace(
            bot_token="token", admins={42}, miniapp_admin_url="https://tarot.example/admin.html"
        ),
    )
    monkeypatch.setattr(telegram, "make_bot", FakeBot)
    asyncio.run(telegram.notify_new_request(123, "Клиент", "Мой вопрос", "Три карты"))

    assert len(sent) == 1
    assert sent[0][0] == 42
    assert "Заявка №123" in sent[0][1]
    assert "Мой вопрос" in sent[0][1]
    keyboard = sent[0][2]["reply_markup"]
    button = keyboard.inline_keyboard[0][0]
    assert button.text == "Открыть панель администратора"
    assert button.web_app.url == "https://tarot.example/admin.html"


def test_start_keyboard_routes_admins_to_admin_webapp_and_clients_to_client_app():
    from types import SimpleNamespace

    settings = SimpleNamespace(
        admins={42},
        miniapp_url="https://example.com/client",
        miniapp_admin_url="https://example.com/admin.html",
    )

    admin = start_keyboard(settings, 42)
    client = start_keyboard(settings, 99)

    assert [row[0].text for row in admin.keyboard] == ["Открыть панель администратора"]
    assert [row[0].text for row in client.keyboard] == ["Открыть расклад"]
    assert admin.keyboard[0][0].web_app.url == settings.miniapp_admin_url


def test_empty_telegram_proxy_is_treated_as_unset(monkeypatch):
    from types import SimpleNamespace

    captured = {}

    class FakeSession:
        def __init__(self, *, proxy):
            captured["proxy"] = proxy

    class FakeBot:
        def __init__(self, token, *, session, server, default):
            captured["token"] = token
            captured["session"] = session

    class FakeServer:
        @staticmethod
        def from_base(value):
            return value

    monkeypatch.setattr(telegram, "get_settings", lambda: SimpleNamespace(
        telegram_proxy="", bot_api_base="https://api.telegram.org", bot_token="test-token"
    ))
    monkeypatch.setattr(telegram, "AiohttpSession", FakeSession)
    monkeypatch.setattr(telegram, "TelegramAPIServer", FakeServer)
    monkeypatch.setattr(telegram, "Bot", FakeBot)

    telegram.make_bot()

    assert captured["proxy"] is None


def test_client_sender_preserves_only_renderer_supplied_html(monkeypatch):
    sent = []

    class Session:
        async def close(self):
            return None

    class FakeBot:
        session = Session()

        async def send_message(self, telegram_id, text):
            sent.append((telegram_id, text))

    monkeypatch.setattr(telegram, "make_bot", FakeBot)
    asyncio.run(telegram.send_client_message(42, "<b>plain input</b>"))
    asyncio.run(
        telegram.send_client_message(42, "editable text", html_chunks=["<b>renderer output</b>"])
    )

    assert sent == [
        (42, "&lt;b&gt;plain input&lt;/b&gt;"),
        (42, "<b>renderer output</b>"),
    ]
