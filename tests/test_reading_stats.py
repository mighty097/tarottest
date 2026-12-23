from app.api import routes
from app.db import Interpretation, TarotRequest, User
from app.services.reading_stats import build_edit_stats


def test_edit_stats_store_only_lengths_similarity_and_timestamp():
    result = build_edit_stats("Сгенерированный черновик", "Отредактированный итог")

    assert result["draft_length"] == len("Сгенерированный черновик")
    assert result["final_length"] == len("Отредактированный итог")
    assert 0 <= result["similarity"] <= 1
    assert result["sent_at"]
    assert "question" not in result
    assert "text" not in result


def test_admin_edit_statistics_do_not_include_user_question(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        owner = User(telegram_id=543210, first_name="Тест")
        db.add(owner)
        db.flush()
        request = TarotRequest(
            user_id=owner.id,
            question="ЭТОТ ТЕКСТ НЕ ДОЛЖЕН ПОПАСТЬ В СТАТИСТИКУ",
            status="sent",
        )
        db.add(request)
        db.flush()
        db.add(
            Interpretation(
                request_id=request.id,
                version=1,
                text="Финальная трактовка",
                generated_text="Черновик",
                status="sent",
                edit_stats=build_edit_stats("Черновик", "Финальная трактовка"),
            )
        )
        db.flush()

        result = routes.get_edit_statistics({"user": {"id": 1}}, db)

    assert len(result["items"]) == 1
    assert "ЭТОТ ТЕКСТ" not in str(result)
    assert set(result["items"][0]) == {
        "request_id",
        "version",
        "draft_length",
        "final_length",
        "similarity",
        "edited_positions",
        "total_positions",
        "edited_position_share",
        "sent_at",
    }


def test_admin_settings_cannot_enable_auto_send_during_evaluation(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        result = routes.update_admin_settings(
            routes.RuntimeSettings(auto_send=True, critic_enabled=True),
            {"user": {"id": 1}},
            db,
        )
        stored = db.get(routes.Setting, "runtime")

    assert result["auto_send"] is False
    assert result["critic_enabled"] is False
    assert stored.value["auto_send"] is False
    assert stored.value["critic_enabled"] is False


def test_admin_settings_hide_legacy_auto_send_true_value(database, monkeypatch):
    monkeypatch.setattr(routes, "require_admin", lambda _user: None)
    with database() as db:
        db.add(routes.Setting(key="runtime", value={"auto_send": True, "critic_enabled": True}))
        db.flush()
        result = routes.get_admin_settings({"user": {"id": 1}}, db)

    assert result["auto_send"] is False
    assert result["critic_enabled"] is False


def test_edit_stats_measure_share_of_changed_positions_without_question_text():
    structured = {
        "positions": [
            {"interpretation": "Исходная трактовка один"},
            {"interpretation": "Исходная трактовка два"},
        ]
    }
    result = build_edit_stats(
        "Исходная трактовка один\nИсходная трактовка два",
        "Исправленная трактовка один\nИсходная трактовка два",
        structured,
    )
    assert result["edited_positions"] == 1
    assert result["total_positions"] == 2
    assert result["edited_position_share"] == 0.5


def test_edit_share_compares_positions_by_id_and_keeps_empty_positions_in_denominator():
    result = build_edit_stats(
        "Повторяющийся текст\nПовторяющийся текст",
        "Новая версия\nПовторяющийся текст",
        structured={
            "positions": [
                {"position_id": "p1", "interpretation": "Новая версия"},
                {"position_id": "p2", "interpretation": "Повторяющийся текст"},
                {"position_id": "p3", "interpretation": "Добавленный текст"},
            ]
        },
        generated_positions={
            "p1": "Повторяющийся текст",
            "p2": "Повторяющийся текст",
            "p3": "",
        },
    )

    assert result["edited_positions"] == 1
    assert result["total_positions"] == 3
    assert result["edited_position_share"] == 0.3333


def test_edit_share_counts_removed_nonempty_position_as_edited():
    result = build_edit_stats(
        "Исходный текст позиции",
        "",
        structured={"positions": []},
        generated_positions={"p1": "Исходный текст позиции"},
    )

    assert result["edited_positions"] == 1
    assert result["total_positions"] == 1
    assert result["edited_position_share"] == 1.0
    assert "question" not in result


def test_edit_share_uses_original_generation_snapshot_after_structured_field_was_accepted():
    current_structured = {
        "positions": [
            {"position_id": "position_1", "interpretation": "Принятый вариант один"},
            {"position_id": "position_2", "interpretation": "Исходная трактовка два"},
        ]
    }
    result = build_edit_stats(
        "Исходная трактовка один\nИсходная трактовка два",
        "Принятый вариант один\nИсходная трактовка два",
        structured=current_structured,
        generated_positions={
            "position_1": "Исходная трактовка один",
            "position_2": "Исходная трактовка два",
        },
    )
    assert result["edited_positions"] == 1
    assert result["total_positions"] == 2
    assert result["edited_position_share"] == 0.5
