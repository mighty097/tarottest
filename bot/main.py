import asyncio
import logging

from aiogram import Dispatcher, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message, WebAppInfo
from sqlalchemy import select

from app.core.config import get_settings
from app.db import SessionLocal, TarotRequest, User
from bot.telegram import make_bot

logging.basicConfig(level=logging.INFO)
router = Router()


@router.message(CommandStart())
async def start(message: Message) -> None:
    settings = get_settings()
    keyboard = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Открыть приложение", web_app=WebAppInfo(url=settings.miniapp_url)
                )
            ]
        ]
    )
    await message.answer(
        "Добро пожаловать! Здесь можно задать свой вопрос или выбрать готовый расклад. "
        "Таролог вручную вытянет карты, подготовит трактовку и отправит её вам.\n\n"
        "Откройте приложение, чтобы создать заявку и следить за её статусом.",
        reply_markup=keyboard,
    )


@router.message(Command("help"))
async def help_command(message: Message) -> None:
    await message.answer(
        "/start — открыть приложение\n/status — мои заявки\n/forget — удалить мои данные"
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
