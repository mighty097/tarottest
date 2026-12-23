import json

from app.api import routes
from app.db import TarotRequest, User
from app.services import ollama


def test_position_description_uses_manual_title_and_returns_only_meaning(monkeypatch):
    captured = {}

    def fake_chat(self, messages, *, schema=None):
        captured["prompt"] = json.loads(messages[1]["content"])
        captured["schema"] = schema
        return json.dumps(
            {"meaning": "Показывает, какой ресурс доступен и на что можно опереться."},
            ensure_ascii=False,
        )

    monkeypatch.setattr(ollama.OllamaClient, "chat", fake_chat)
    result = ollama.generate_spread_position_meaning(
        name_ru="Мой авторский расклад",
        position_title="Что поможет мне восстановить силы?",
        question="Как пройти непростой период?",
    )

    assert captured["prompt"]["spread_name"] == "Мой авторский расклад"
    assert captured["prompt"]["position_title"] == "Что поможет мне восстановить силы?"
    assert "meaning" in captured["schema"]["properties"]
    assert result.startswith("Показывает")


def test_full_spread_regeneration_preserves_position_count_and_numbering(monkeypatch):
    def fake_chat(self, messages, *, schema=None):
        return json.dumps(
            {
                "positions": [
                    {
                        "n": 1,
                        "title": "Новая первая позиция",
                        "meaning": "Описание первой позиции достаточно подробное.",
                    },
                    {
                        "n": 2,
                        "title": "Новая вторая позиция",
                        "meaning": "Описание второй позиции достаточно подробное.",
                    },
                ]
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(ollama.OllamaClient, "chat", fake_chat)
    result = ollama.regenerate_spread_positions(
        name_ru="Авторское название",
        question="Вопрос",
        positions=[
            {"n": 1, "title": "Старое название 1", "meaning": "Старое описание 1"},
            {"n": 2, "title": "Старое название 2", "meaning": "Старое описание 2"},
        ],
    )

    assert [item["n"] for item in result] == [1, 2]
    assert result[0]["title"] == "Новая первая позиция"


def test_spread_description_is_generated_from_user_entered_name(monkeypatch):
    captured = {}

    def fake_chat(self, messages, *, schema=None):
        captured["prompt"] = json.loads(messages[1]["content"])
        return json.dumps(
            {"when": "Подходит для спокойного рассмотрения нескольких сторон одной ситуации."},
            ensure_ascii=False,
        )

    monkeypatch.setattr(ollama.OllamaClient, "chat", fake_chat)
    result = ollama.generate_spread_description(
        name_ru="Название, которое я придумал сам",
        positions=[{"n": 1, "title": "Что важно?", "meaning": "Главная тема."}],
    )

    assert captured["prompt"]["spread_name"] == "Название, которое я придумал сам"
    assert result.startswith("Подходит")


def test_full_spread_regeneration_uses_author_brief_and_can_change_structure(monkeypatch):
    captured = {}

    def fake_chat(self, messages, *, schema=None):
        captured["prompt"] = json.loads(messages[1]["content"])
        captured["system"] = messages[0]["content"]
        captured["schema"] = schema
        return json.dumps(
            {
                "positions": [
                    {
                        "n": 1,
                        "title": "Что осталось между нами?",
                        "meaning": (
                            "Помогает рассмотреть сохраняющуюся связь и её актуальное содержание."
                        ),
                    },
                    {
                        "n": 2,
                        "title": "Что мешает сближению?",
                        "meaning": (
                            "Показывает обстоятельства и внутренние противоречия, "
                            "затрудняющие контакт."
                        ),
                    },
                    {
                        "n": 3,
                        "title": "Какой следующий шаг уместен?",
                        "meaning": (
                            "Помогает определить реалистичное направление дальнейших действий."
                        ),
                    },
                ]
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(ollama.OllamaClient, "chat", fake_chat)
    result = ollama.regenerate_full_spread(
        name_ru="После расставания",
        description=(
            "Рассмотреть, что осталось после отношений, что мешает двигаться дальше "
            "и какой шаг будет бережным."
        ),
        question="Как мне разобраться с прошлым?",
        current_positions=[{"n": 1, "title": "Старое", "meaning": "Старое описание позиции."}],
    )

    assert captured["prompt"]["author_brief"].startswith("Рассмотреть, что осталось")
    assert captured["prompt"]["old_positions_for_reference_only"][0]["title"] == "Старое"
    assert "не повтор предыдущей версии" in captured["system"]
    assert captured["schema"]["properties"]["positions"]["maxItems"] == 14
    assert len(result) == 3
    assert result[0]["title"] == "Что осталось между нами?"


def test_admin_requests_include_saved_draws_for_refresh_restore(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543298, first_name="Клиент")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status="spread_ready",
            spread_json={
                "name_ru": "Моя схема",
                "positions": [{"n": 1, "title": "Суть", "meaning": "Описание позиции."}],
            },
        )
        db.add(request)
        db.flush()
        from app.db import Draw

        db.add(Draw(request_id=request.id, position_n=1, card_id="quills_01", reversed=True))
        db.commit()

        result = routes.admin_requests({"user": {"id": 123}}, db)

        assert result[0]["draws"] == [{"position_n": 1, "card_id": "quills_01", "reversed": True}]


def test_approving_changed_spread_clears_incompatible_saved_draws(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543297, first_name="Клиент")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status="cards_pending",
            spread_json={
                "name_ru": "Старая схема",
                "positions": [{"n": 1, "title": "Суть", "meaning": "Старое описание позиции."}],
            },
        )
        db.add(request)
        db.flush()
        from app.db import Draw

        db.add(Draw(request_id=request.id, position_n=1, card_id="quills_01", reversed=False))
        db.commit()

        result = routes.approve_spread(
            request.id,
            routes.SpreadEdit(
                name_ru="Новая схема",
                when=(
                    "Новая концепция расклада, описывающая совершенно другую "
                    "последовательность аспектов."
                ),
                positions=[
                    {
                        "n": 1,
                        "title": "Первый аспект",
                        "meaning": "Достаточно подробное описание первого аспекта.",
                    },
                    {
                        "n": 2,
                        "title": "Второй аспект",
                        "meaning": "Достаточно подробное описание второго аспекта.",
                    },
                ],
            ),
            {"user": {"id": 123}},
            db,
        )

        assert result["status"] == "spread_ready"
        assert db.query(Draw).filter(Draw.request_id == request.id).count() == 0


def test_approving_regenerated_spread_preserves_selected_cards_by_position(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543293, first_name="Клиент")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status="cards_pending",
            spread_json={
                "name_ru": "Старая схема",
                "positions": [
                    {"n": 1, "title": "Суть", "meaning": "Старое описание первой позиции."},
                    {"n": 2, "title": "Развитие", "meaning": "Старое описание второй позиции."},
                ],
            },
        )
        db.add(request)
        db.flush()
        from app.db import Draw

        db.add_all(
            [
                Draw(request_id=request.id, position_n=1, card_id="quills_01", reversed=False),
                Draw(request_id=request.id, position_n=2, card_id="coins_01", reversed=True),
            ]
        )
        db.commit()

        result = routes.approve_spread(
            request.id,
            routes.SpreadEdit(
                name_ru="Обновлённая схема",
                when="Новая структура для более подробного рассмотрения вопроса.",
                positions=[
                    {
                        "n": 1,
                        "title": "Новая первая позиция",
                        "meaning": "Новое описание первой позиции достаточно подробное.",
                    },
                    {
                        "n": 2,
                        "title": "Новая вторая позиция",
                        "meaning": "Новое описание второй позиции достаточно подробное.",
                    },
                    {
                        "n": 3,
                        "title": "Новая третья позиция",
                        "meaning": "Новое описание третьей позиции достаточно подробное.",
                    },
                ],
                force_reset=True,
                preserve_draws=True,
                preserved_draws=[
                    routes.DrawInput(position_n=1, card_id="quills_01"),
                    routes.DrawInput(position_n=2, card_id="coins_01", reversed=True),
                ],
            ),
            {"user": {"id": 123}},
            db,
        )

        saved = db.query(Draw).filter(Draw.request_id == request.id).order_by(Draw.position_n).all()
        assert result["schema_changed"] is True
        assert result["draws_reset"] is False
        assert result["draws_preserved"] == 2
        db.refresh(request)
        assert "preserve_draws" not in request.spread_json
        assert "preserved_draws" not in request.spread_json
        assert [(item.position_n, item.card_id, item.reversed) for item in saved] == [
            (1, "quills_01", False),
            (2, "coins_01", True),
        ]


def test_draft_ready_request_can_switch_spread_and_invalidates_old_cards_and_draft(
    database, monkeypatch
):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543296, first_name="Клиент")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status="draft_ready",
            spread_json={
                "name_ru": "Старая схема",
                "when": "Старый замысел расклада.",
                "positions": [{"n": 1, "title": "Суть", "meaning": "Старое описание позиции."}],
                "clarifier": False,
            },
        )
        db.add(request)
        db.flush()
        from app.db import Draw, Interpretation

        db.add(Draw(request_id=request.id, position_n=1, card_id="quills_01", reversed=False))
        old_draft = Interpretation(
            request_id=request.id,
            version=1,
            text="Старая трактовка",
            generated_text="Старая трактовка",
        )
        db.add(old_draft)
        db.commit()

        result = routes.approve_spread(
            request.id,
            routes.SpreadEdit(
                name_ru="Совершенно другая схема",
                when="Новый замысел, который рассматривает ситуацию с другой стороны.",
                positions=[
                    {
                        "n": 1,
                        "title": "Новая перспектива",
                        "meaning": "Рассматривает новый аспект ситуации и его значение.",
                    }
                ],
            ),
            {"user": {"id": 123}},
            db,
        )

        db.refresh(request)
        db.refresh(old_draft)
        assert result["status"] == "spread_ready"
        assert result["schema_changed"] is True
        assert result["draws_reset"] is True
        assert request.status == "spread_ready"
        assert db.query(Draw).filter(Draw.request_id == request.id).count() == 0
        assert old_draft.status == "superseded"
        assert old_draft.text == "Старая трактовка"


def test_approving_unchanged_spread_keeps_existing_draft_and_cards(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543295, first_name="Клиент")
        db.add(owner)
        db.flush()
        spread = {
            "name_ru": "Моя схема",
            "when": "Описание схемы, которое остаётся прежним.",
            "layout": "Линия",
            "positions": [{"n": 1, "title": "Суть", "meaning": "Описание позиции."}],
            "clarifier": False,
        }
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status="draft_ready",
            spread_json=spread,
        )
        db.add(request)
        db.flush()
        from app.db import Draw, Interpretation

        db.add(Draw(request_id=request.id, position_n=1, card_id="quills_01", reversed=False))
        draft = Interpretation(request_id=request.id, version=1, text="Готовый черновик")
        db.add(draft)
        db.commit()

        result = routes.approve_spread(
            request.id,
            routes.SpreadEdit(**spread),
            {"user": {"id": 123}},
            db,
        )

        assert result["status"] == "draft_ready"
        assert result["schema_changed"] is False
        assert result["draws_reset"] is False
        assert db.query(Draw).filter(Draw.request_id == request.id).count() == 1
        db.refresh(draft)
        assert draft.status == "draft"


def test_explicit_full_rebuild_resets_cards_even_if_model_returns_same_schema(
    database, monkeypatch
):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543294, first_name="Клиент")
        db.add(owner)
        db.flush()
        spread = {
            "name_ru": "Моя схема",
            "when": "Описание схемы, которое остаётся прежним.",
            "positions": [{"n": 1, "title": "Суть", "meaning": "Описание позиции."}],
            "clarifier": False,
        }
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status="draft_ready",
            spread_json=spread,
        )
        db.add(request)
        db.flush()
        from app.db import Draw, Interpretation

        db.add(Draw(request_id=request.id, position_n=1, card_id="quills_01", reversed=False))
        draft = Interpretation(request_id=request.id, version=1, text="Старая трактовка")
        db.add(draft)
        db.commit()

        result = routes.approve_spread(
            request.id,
            routes.SpreadEdit(**spread, force_reset=True),
            {"user": {"id": 123}},
            db,
        )

        assert result["schema_changed"] is True
        assert result["draws_reset"] is True
        assert result["status"] == "spread_ready"
        assert db.query(Draw).filter(Draw.request_id == request.id).count() == 0
        db.refresh(draft)
        assert draft.status == "superseded"


def test_admin_position_regeneration_does_not_persist_before_spread_is_approved(
    database, monkeypatch
):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    monkeypatch.setattr(
        ollama,
        "generate_spread_position_meaning",
        lambda **_kwargs: "Новое описание позиции, которое пока не сохраняется автоматически.",
    )
    with database() as db:
        owner = User(telegram_id=543299, first_name="Клиент")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="Тестовый вопрос",
            status="spread_ready",
            spread_json={
                "name_ru": "Моя схема",
                "positions": [{"n": 1, "title": "Моя позиция", "meaning": "Старое описание"}],
            },
        )
        db.add(request)
        db.commit()

        result = routes.regenerate_position_meaning(
            request.id,
            routes.RegeneratePositionMeaningInput(position_n=1, title="Моя позиция"),
            {"user": {"id": 123}},
            db,
        )

        assert result["meaning"].startswith("Новое описание")
        db.refresh(request)
        assert request.spread_json["positions"][0]["meaning"] == "Старое описание"
