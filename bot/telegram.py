import html
import logging

from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.enums import ParseMode
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, WebAppInfo

from app.core.config import get_settings

log = logging.getLogger(__name__)


def make_bot() -> Bot:
    settings = get_settings()
    session = AiohttpSession(proxy=settings.telegram_proxy or None)
    server = TelegramAPIServer.from_base(settings.bot_api_base)
    return Bot(
        settings.bot_token,
        session=session,
        server=server,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )


def split_telegram_text(value: str, limit: int = 4000) -> list[str]:
    chunks: list[str] = []
    current = ""
    for paragraph in value.split("\n\n"):
        while len(paragraph) > limit:
            if current:
                chunks.append(current)
                current = ""
            split_at = paragraph.rfind(" ", 0, limit)
            split_at = split_at if split_at > 0 else limit
            chunks.append(paragraph[:split_at])
            paragraph = paragraph[split_at:].lstrip()
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) > limit:
            if current:
                chunks.append(current)
            current = paragraph
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


async def notify_new_request(
    request_id: int, first_name: str, question: str, title: str, *, priority: bool = False
) -> None:
    settings = get_settings()
    if not settings.bot_token or not settings.admins:
        return
    bot = make_bot()
    heading = (
        "<b>ПРИОРИТЕТ: требуется личное внимание ведущего</b>"
        if priority
        else "<b>Новая заявка на расклад</b>"
    )
    text = (
        f"{heading}\n"
        f"Заявка №{request_id}\n"
        f"Клиент: {html.escape(first_name or 'Без имени')}\n"
        f"Тема: {html.escape(title)}\n"
        f"Вопрос: {html.escape(question or 'Готовый расклад')}"
    )
    reply_markup = None
    if settings.miniapp_admin_url:
        reply_markup = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Открыть панель администратора",
                        web_app=WebAppInfo(url=settings.miniapp_admin_url),
                    )
                ]
            ]
        )
    else:
        text += "\n\nПанель администратора не настроена: MINIAPP_ADMIN_URL."
    try:
        for admin_id in settings.admins:
            try:
                await bot.send_message(admin_id, text, reply_markup=reply_markup)
            except Exception:
                log.exception("Could not notify admin %s about request %s", admin_id, request_id)
    finally:
        await bot.session.close()


async def send_client_message(
    telegram_id: int,
    text: str,
    *,
    html_chunks: list[str] | None = None,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    bot = make_bot()
    try:
        chunks = html_chunks if html_chunks is not None else split_telegram_text(text)
        for index, chunk in enumerate(chunks):
            safe_chunk = chunk if html_chunks is not None else html.escape(chunk)
            if index == len(chunks) - 1 and reply_markup:
                await bot.send_message(telegram_id, safe_chunk, reply_markup=reply_markup)
            else:
                await bot.send_message(telegram_id, safe_chunk)
    finally:
        await bot.session.close()


def feedback_keyboard(request_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Совпало", callback_data=f"feedback:{request_id}:matched"
                ),
                InlineKeyboardButton(
                    text="Частично", callback_data=f"feedback:{request_id}:partially"
                ),
                InlineKeyboardButton(
                    text="Не совпало", callback_data=f"feedback:{request_id}:not_matched"
                ),
            ]
        ]
    )


async def notify_admin_failure(request_id: int, reason: str) -> None:
    settings = get_settings()
    if not settings.bot_token or not settings.admins:
        return
    bot = make_bot()
    text = (
        "<b>Требуется внимание администратора</b>\n"
        f"Заявка №{request_id}\nПричина: {html.escape(reason[:500])}"
    )
    try:
        for admin_id in settings.admins:
            try:
                await bot.send_message(admin_id, text)
            except Exception:
                log.exception(
                    "Could not notify admin %s about failed request %s", admin_id, request_id
                )
    finally:
        await bot.session.close()
