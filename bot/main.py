import asyncio
import logging
from datetime import UTC, datetime

from aiogram import Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    CallbackQuery,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
    WebAppInfo,
)
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import select

from app.core.config import get_settings
from app.db import Feedback, SessionLocal, TarotRequest, User
from bot.telegram import make_bot

logging.basicConfig(level=logging.INFO)
router = Router()


def start_keyboard(settings, user_id: int | None) -> ReplyKeyboardMarkup:
    is_admin = user_id is not None and user_id in settings.admins
    app_url = (
        settings.miniapp_admin_url
        if is_admin and settings.miniapp_admin_url
        else settings.miniapp_url
    )
    button_text = "Открыть панель администратора" if is_admin else "Открыть расклад"
    rows = [
        [KeyboardButton(text=button_text, web_app=WebAppInfo(url=app_url))]
    ]
    return ReplyKeyboardMarkup(keyboard=rows, resize_keyboard=True, is_persistent=True)


@router.message(CommandStart())
async def start(message: Message) -> None:
    settings = get_settings()
    keyboard = start_keyboard(settings, message.from_user.id if message.from_user else None)
    await message.answer(
        "Добро пожаловать! Здесь можно задать свой вопрос или выбрать готовый расклад. "
        "Таролог вручную вытянет карты, подготовит трактовку и отправит её вам.\n\n"
        "Откройте приложение, чтобы создать заявку и следить за её статусом.",
        reply_markup=keyboard,
    )


@router.message(F.web_app_data)
async def receive_web_app_data(message: Message) -> None:
    sender = message.from_user
    if not sender or not message.web_app_data:
        return
    import json

    from app.api.routes import NewRequest, create_request

    try:
        payload = json.loads(message.web_app_data.data)
        if not isinstance(payload, dict) or payload.pop("type", None) != "new_request":
            raise ValueError("Неизвестный тип отправленной формы")
        body = NewRequest.model_validate(payload)
        with SessionLocal() as db:
            result = await create_request(
                body,
                {
                    "user": {
                        "id": sender.id,
                        "first_name": sender.first_name or "",
                        "username": sender.username,
                    }
                },
                db,
            )
        if result.get("duplicate"):
            await message.answer(f"Такая заявка уже существует: №{result['id']}.")
    except (ValueError, TypeError, ValidationError, HTTPException) as exc:
        detail = getattr(exc, "detail", None) or str(exc)
        await message.answer(f"Не удалось принять заявку: {detail}")
    except Exception:
        logging.exception("Could not process Telegram Web App data")
        await message.answer("Не удалось обработать заявку. Попробуйте ещё раз или напишите позже.")


@router.message(Command("help"))
async def help_command(message: Message) -> None:
    await message.answer(
        "/start — открыть приложение\n/status — мои заявки\n"
        "/memory — настройки персонализации\n/memory_on — разрешить персонализацию\n"
        "/memory_off — отключить персонализацию\n/memory_clear — очистить память\n"
        "/forget — удалить мои данные"
    )


@router.message(Command("memory"))
async def memory_status(message: Message) -> None:
    sender = message.from_user
    if not sender:
        return
    with SessionLocal() as db:
        owner = db.scalar(select(User).where(User.telegram_id == sender.id))
        enabled = owner is None or owner.personalization_enabled
        from app.api.routes import _personalization_history

        items = _personalization_history(db, owner, include_disabled=True) if owner else []
    state = "включена" if enabled else "выключена"
    remembered = "\n".join(
        f"• {item['date']} · {item['spread']} · тема: {item['topic']} · "
        f"{len(item['cards'])} карт · оценка: {item['feedback']}"
        for item in items
    )
    await message.answer(
        f"Персонализация сейчас {state}.\n"
        "При включении в будущих трактовках модель сможет учитывать до пяти завершённых "
        "раскладов: широкую тему, схему, карты, ориентации и вашу оценку. Вопросы, тексты "
        "трактовок и свободные комментарии в память модели не передаются.\n\n"
        + (
            "Сейчас сохранено (не передаётся модели, пока память выключена):\n" + remembered
            if remembered and not enabled
            else "Сейчас в памяти:\n" + remembered
            if remembered
            else "Сохранённых записей пока нет.\n"
        )
        + "\nВключить: /memory_on\nОтключить: /memory_off\n"
        "Очистить память: /memory_clear\nУдалить все данные: /forget"
    )


@router.message(Command("memory_on"))
async def memory_enable(message: Message) -> None:
    sender = message.from_user
    if not sender:
        return
    with SessionLocal() as db:
        owner = db.scalar(select(User).where(User.telegram_id == sender.id))
        if not owner:
            owner = User(
                telegram_id=sender.id,
                first_name=sender.first_name or "",
                username=sender.username,
            )
            db.add(owner)
        if not owner.personalization_enabled:
            owner.personalization_reset_at = datetime.now(UTC).replace(tzinfo=None)
        owner.personalization_enabled = True
        db.commit()
    await message.answer(
        "Персонализация включена. В будущих трактовках будут автоматически учитываться до "
        "пяти завершённых раскладов после момента включения и ваши оценки. Изменить выбор "
        "можно командой /memory_off. Посмотреть сохранённое: /memory."
    )


@router.message(Command("memory_off"))
async def memory_disable(message: Message) -> None:
    sender = message.from_user
    if not sender:
        return
    with SessionLocal() as db:
        owner = db.scalar(select(User).where(User.telegram_id == sender.id))
        if not owner:
            owner = User(
                telegram_id=sender.id,
                first_name=sender.first_name or "",
                username=sender.username,
            )
            db.add(owner)
        owner.personalization_enabled = False
        db.commit()
    await message.answer(
        "Персонализация отключена. Прошлые данные не будут передаваться модели в новых "
        "трактовках. Очистить историю памяти можно командой /memory_clear, а все заявки, "
        "оценки и данные — командой /forget."
    )


@router.message(Command("memory_clear"))
async def memory_clear(message: Message) -> None:
    sender = message.from_user
    if not sender:
        return
    with SessionLocal() as db:
        owner = db.scalar(select(User).where(User.telegram_id == sender.id))
        if owner:
            owner.personalization_reset_at = datetime.now(UTC).replace(tzinfo=None)
            db.commit()
    await message.answer(
        "История персонализации очищена. Сами заявки и трактовки остались в истории. "
        "Если память включена, новые записи начнут собираться с этого момента."
    )


@router.message(Command("status"))
async def status_command(message: Message) -> None:
    sender = message.from_user
    if not sender:
        return
    with SessionLocal() as db:
        owner = db.scalar(select(User).where(User.telegram_id == sender.id))
        if not owner:
            await message.answer("У вас пока нет заявок.")
            return
        rows = db.scalars(
            select(TarotRequest)
            .where(TarotRequest.user_id == owner.id)
            .order_by(TarotRequest.id.desc())
            .limit(10)
        ).all()
        if not rows:
            await message.answer("У вас пока нет заявок.")
            return
        await message.answer("\n".join(f"#{row.id}: {row.status}" for row in rows))


@router.message(Command("forget"))
async def forget_command(message: Message) -> None:
    from app.api.routes import forget_user_data

    sender = message.from_user
    if not sender:
        return
    with SessionLocal() as db:
        forget_user_data(sender.id, db)
    await message.answer("Ваши данные и заявки удалены.")


@router.callback_query(F.data.startswith("feedback:"))
async def save_feedback(callback: CallbackQuery) -> None:
    sender = callback.from_user
    parts = (callback.data or "").split(":")
    if not sender or len(parts) != 3:
        await callback.answer("Не удалось сохранить оценку.", show_alert=True)
        return
    try:
        request_id = int(parts[1])
    except ValueError:
        await callback.answer("Неизвестная заявка.", show_alert=True)
        return
    rating = parts[2]
    if rating not in {"matched", "partially", "not_matched"}:
        await callback.answer("Неизвестная оценка.", show_alert=True)
        return
    with SessionLocal() as db:
        owner = db.scalar(select(User).where(User.telegram_id == sender.id))
        request = db.get(TarotRequest, request_id)
        if not owner or not request or request.user_id != owner.id:
            await callback.answer("Эта заявка вам не принадлежит.", show_alert=True)
            return
        if request.status != "sent":
            await callback.answer("Оценить можно только отправленный расклад.", show_alert=True)
            return
        feedback = db.scalar(select(Feedback).where(Feedback.request_id == request_id))
        if feedback:
            feedback.rating = rating
            feedback.updated_at = datetime.now(UTC)
        else:
            db.add(
                Feedback(
                    request_id=request_id,
                    user_id=owner.id,
                    rating=rating,
                    created_at=datetime.now(UTC),
                    updated_at=datetime.now(UTC),
                )
            )
        db.commit()
    await callback.answer("Спасибо! Оценка сохранена.")
    if isinstance(callback.message, Message):
        await callback.message.edit_reply_markup(reply_markup=None)


async def main() -> None:
    settings = get_settings()
    if not settings.bot_token:
        raise RuntimeError("BOT_TOKEN is required")
    bot = make_bot()
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    try:
        await dispatcher.start_polling(bot)
    finally:
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
