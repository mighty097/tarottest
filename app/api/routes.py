import ipaddress
import logging
from collections.abc import Sequence
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import current_user, get_db, require_admin
from app.core.config import get_settings
from app.core.security import validate_init_data, worker_auth
from app.core.states import RequestStatus, transition
from app.db import AuditLog, Draw, Feedback, Interpretation, Job, Setting, TarotRequest, User
from app.services.catalog import catalog
from app.services.lab_run_log import append_lab_run
from app.services.queue import claim, enqueue, fail_expired_jobs
from app.services.reading_stats import build_edit_stats
from app.services.validation import SpreadPosition
from app.worker.engine import is_crisis, is_sensitive
from bot.telegram import (
    feedback_keyboard,
    notify_admin_failure,
    notify_new_request,
    send_client_message,
)

router = APIRouter()
log = logging.getLogger(__name__)


def _is_local_lab_request(request: Request) -> bool:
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

    def is_loopback_name(value: str | None) -> bool:
        if not value:
            return False
        hostname = value.strip().lower()
        if hostname.startswith("["):
            hostname = hostname[1:].split("]", 1)[0]
        else:
            hostname = hostname.split(":", 1)[0]
        if hostname == "localhost":
            return True
        try:
            return ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            return False

    if not is_loopback_name(request.headers.get("host")):
        return False
    origin = request.headers.get("origin")
    if origin and not is_loopback_name(urlsplit(origin).hostname):
        return False
    referer = request.headers.get("referer")
    if referer and not is_loopback_name(urlsplit(referer).hostname):
        return False
    return True


def _has_active_interpretation_job(db: Session, request_id: int) -> bool:
    return (
        db.scalar(
            select(Job.id).where(
                Job.type == "interpret",
                Job.status.in_(["queued", "running"]),
                Job.payload["request_id"].as_integer() == request_id,
            )
        )
        is not None
    )


def lab_user(
    request: Request,
    x_telegram_init_data: str | None = Header(default=None),
    x_local_admin: str | None = Header(default=None),
) -> dict:
    """Allow Telegram admins, or an explicitly enabled loopback-only local lab."""
    settings = get_settings()
    if x_telegram_init_data:
        if not settings.bot_token:
            raise HTTPException(401, "Telegram authorization is not configured")
        try:
            user = validate_init_data(
                x_telegram_init_data, settings.bot_token, settings.init_data_max_age_seconds
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(401, str(exc)) from exc
        require_admin(user)
        return user
    if (
        getattr(settings, "local_admin_enabled", False)
        and x_local_admin == "1"
        and _is_local_lab_request(request)
        and getattr(settings, "admins", set())
    ):
        admin_id = min(settings.admins)
        return {"user": {"id": admin_id, "first_name": "Local admin"}}
    if settings.lab_local_test_mode and _is_local_lab_request(request):
        return {"user": {"id": -1, "first_name": "Local lab"}}
    raise HTTPException(401, "Telegram authorization required")


def _visible_interpretation_flags(flags: list[dict] | None) -> list[dict]:
    hidden = {"position_causality", "synthesis_causality", "repair_no_change"}
    return [flag for flag in (flags or []) if flag.get("code") not in hidden]


def _structured_prose_snapshot(value: dict | None) -> tuple[dict[str, str], str, str]:
    value = value if isinstance(value, dict) else {}
    positions = value.get("positions", [])
    if not isinstance(positions, list):
        positions = []
    by_id = {
        str(entry.get("position_id")): str(entry.get("interpretation", "")).strip()
        for entry in positions
        if isinstance(entry, dict) and entry.get("position_id")
    }
    return (
        by_id,
        str(value.get("synthesis", "")).strip(),
        str(value.get("advice", "")).strip(),
    )


def _structured_prose_from_rendered_text(
    text: str, facts: dict, current_structured: dict
) -> dict | None:
    """Extract the exact editable prose fields from the canonical admin text view.

    Older stored readings may not contain the rendering metadata needed for a safe
    round-trip. Those records retain their legacy behavior; current structured
    readings must parse completely or the edit is rejected rather than validated
    against stale fields.
    """
    facts_positions = facts.get("positions") if isinstance(facts, dict) else None
    current_positions = (
        current_structured.get("positions")
        if isinstance(current_structured, dict)
        else None
    )
    required_fact_keys = ("position_n", "position_title", "card_name", "orientation")
    if not (
        isinstance(facts_positions, list)
        and facts_positions
        and isinstance(current_positions, list)
        and len(current_positions) == len(facts_positions)
        and all(
            isinstance(fact, dict)
            and fact.get("position_id")
            and all(key in fact for key in required_fact_keys)
            for fact in facts_positions
        )
    ):
        return None

    current_by_id = {
        str(entry.get("position_id")): entry
        for entry in current_positions
        if isinstance(entry, dict) and entry.get("position_id")
    }
    if len(current_by_id) != len(facts_positions) or any(
        str(fact["position_id"]) not in current_by_id for fact in facts_positions
    ):
        raise ValueError("Структура черновика не совпадает с проверенными позициями")

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    headers = [f"{fact['position_n']}. {fact['position_title']}" for fact in facts_positions]
    positions: list[tuple[dict, int, int]] = []
    cursor = 0
    for fact, header in zip(facts_positions, headers, strict=True):
        try:
            header_index = lines.index(header, cursor)
        except ValueError as exc:
            raise ValueError(
                f"Не найдена строка позиции «{fact['position_title']}» в тексте черновика"
            ) from exc
        orientation = "перевёрнутая" if fact["orientation"] == "reversed" else "прямая"
        expected_card_line = f"{fact['card_name']} ({orientation})"
        if header_index + 2 >= len(lines) or lines[header_index + 1] != expected_card_line:
            raise ValueError(
                f"Не удалось однозначно определить границы позиции «{fact['position_title']}»"
            )
        positions.append((fact, header_index, header_index + 2))
        cursor = header_index + 1

    try:
        synthesis_index = lines.index("Общая картина", positions[-1][1] + 1)
        advice_index = lines.index("Практический ориентир", synthesis_index + 1)
    except ValueError as exc:
        raise ValueError(
            "В тексте не найдены разделы общего вывода и практического ориентира"
        ) from exc

    updated = deepcopy(current_structured)
    updated_by_id = {
        str(entry["position_id"]): entry for entry in updated["positions"]
    }
    for index, (fact, _header_index, prose_start) in enumerate(positions):
        prose_end = positions[index + 1][1] if index + 1 < len(positions) else synthesis_index
        body_lines = lines[prose_start:prose_end]
        while body_lines and not body_lines[-1].strip():
            body_lines.pop()
        art_line = str(fact.get("art_line") or "").strip()
        if art_line and body_lines and body_lines[-1].strip() == art_line:
            body_lines.pop()
        prose = "\n".join(body_lines).strip()
        if not prose:
            raise ValueError(f"Текст позиции «{fact['position_title']}» не может быть пустым")
        if len(prose) > 700:
            raise ValueError(f"Текст позиции «{fact['position_title']}» превышает 700 символов")
        entry = updated_by_id[str(fact["position_id"])]
        previous_visible_prose = str(entry.get("interpretation", "")).replace("**", "").strip()
        if prose != previous_visible_prose:
            # The model's original fit label no longer describes the edited wording.
            # Mark it unresolved so role-alignment checks do not trust stale metadata.
            entry["position_fit"] = "unclear"
        entry["interpretation"] = prose
        if "position_answer" in entry:
            entry["position_answer"] = prose

    synthesis = "\n".join(lines[synthesis_index + 1 : advice_index]).strip()
    if not synthesis or len(synthesis) > 900:
        raise ValueError("Общий вывод должен содержать от 1 до 900 символов")
    updated["synthesis"] = synthesis

    advice_end = len(lines)
    for marker in ("Фон расклада", "Расклад — повод для размышления, а не прогноз."):
        try:
            marker_index = lines.index(marker, advice_index + 1)
        except ValueError:
            continue
        advice_end = min(advice_end, marker_index)
    advice = "\n".join(lines[advice_index + 1 : advice_end]).strip()
    if not advice or len(advice) > 400:
        raise ValueError("Практический ориентир должен содержать от 1 до 400 символов")
    updated["advice"] = advice
    return updated


def audit(
    db: Session, action: str, request_id: int | None = None, actor_id: int | None = None
) -> None:
    db.add(AuditLog(request_id=request_id, actor_id=actor_id, action=action))


def _interpretation_job_payload(
    request: TarotRequest,
    draws: Sequence[Draw],
    db: Session,
    *,
    hint: str = "",
) -> dict:
    """Build the complete, privacy-bounded context required by the structured worker."""
    settings = get_settings()
    stored = db.get(Setting, "runtime")
    configured = stored.value if stored else {}
    spread = request.spread_json or {}
    deck_id = request.deck or settings.default_deck
    candidate_spread_id = spread.get("id") or spread.get("spread_id")
    _, catalog_spreads, _ = catalog(deck_id)
    known_spread_ids = {item["id"] for item in catalog_spreads}
    if candidate_spread_id not in known_spread_ids | {
        "what_will_happen_5",
        "what_will_happen_day_6",
    }:
        candidate_spread_id = None

    runtime_settings = {
        "ollama_chat_model": configured.get("ollama_chat_model", settings.ollama_chat_model),
        "critic_enabled": False,
        "temperature": configured.get("temperature", settings.structured_reading_temperature),
        "max_interpretation_tokens": configured.get(
            "max_interpretation_tokens", settings.max_interpretation_tokens
        ),
        "max_interpretation_chars": configured.get(
            "max_interpretation_chars", settings.max_interpretation_chars
        ),
        "max_spread_positions": configured.get(
            "max_spread_positions", settings.max_spread_positions
        ),
        "enable_reversals": configured.get("enable_reversals", settings.enable_reversals),
        "signature": configured.get("signature", ""),
    }
    if runtime_settings["critic_enabled"]:
        runtime_settings["ollama_audit_model"] = configured.get(
            "ollama_audit_model", settings.ollama_audit_model
        )
    owner = db.get(User, request.user_id)
    payload = {
        "request_id": request.id,
        "question": request.question.strip() or "Общая трактовка выбранного расклада.",
        "first_name": owner.first_name if owner else "",
        "deck": deck_id,
        "spread_id": candidate_spread_id,
        "spread_name": spread.get("name_ru") or spread.get("name") or "",
        "spread": spread,
        "timeframe": spread.get("timeframe"),
        "clarifier": bool(spread.get("clarifier", False)),
        "draws": [
            {"position_n": item.position_n, "card_id": item.card_id, "reversed": item.reversed}
            for item in draws
        ],
        "runtime_settings": runtime_settings,
    }
    if owner and owner.personalization_enabled:
        payload["personalization_enabled"] = True
    if candidate_spread_id is None:
        payload["positions"] = spread.get("positions", [])
    if hint.strip():
        payload["hint"] = hint.strip()
    return payload


class NewRequest(BaseModel):
    question: str = Field(default="", max_length=500)
    topic: Literal["отношения", "работа", "деньги", "самопознание", "другое"] | None = None
    spread_id: str | None = None
    deck: str | None = None
    timeframe: str | None = Field(default=None, max_length=120)


class DrawInput(BaseModel):
    position_n: int = Field(ge=1, le=14)
    card_id: str
    reversed: bool = False


class CardLineInput(BaseModel):
    line: str = Field(min_length=1, max_length=4000)


class LabReadingInput(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    deck: Literal["jane_austen"] = "jane_austen"
    draws: list[DrawInput] = Field(min_length=1, max_length=14)
    spread_id: str = Field(default="what_will_happen_5", min_length=1, max_length=64)
    clarifier: bool = False

    @model_validator(mode="after")
    def sequential_unique_cards_for_selected_spread(self):
        if self.spread_id == "what_will_happen_day_6":
            expected = 6
        elif self.spread_id == "what_will_happen_5":
            expected = 5
        else:
            try:
                _, spreads, _ = catalog(self.deck)
            except (ValueError, FileNotFoundError) as exc:
                raise ValueError("Колода не найдена") from exc
            spread = next((item for item in spreads if item["id"] == self.spread_id), None)
            if spread is None:
                raise ValueError("Неизвестная схема расклада")
            if not spread.get("selectable", True):
                raise ValueError("Эта техника не является самостоятельным раскладом")
            expected = len(spread.get("positions", []))
        if self.clarifier:
            expected += 1
        if not 1 <= expected <= 14:
            raise ValueError("Поддерживаются расклады от 1 до 14 карт, включая уточнение")
        expected_positions = list(range(1, expected + 1))
        actual_positions = [item.position_n for item in self.draws]
        if len(self.draws) != expected or actual_positions != expected_positions:
            raise ValueError(f"Для выбранного расклада нужны позиции 1–{expected} по порядку")
        if len({item.card_id for item in self.draws}) != expected:
            raise ValueError("В тестовом раскладе карты не должны повторяться")
        return self


class CompleteJob(BaseModel):
    attempts: int = Field(ge=1)
    result: dict = Field(default_factory=dict)
    error: str | None = None


class SpreadEdit(BaseModel):
    id: str | None = None
    spread_id: str | None = None
    mode: str | None = None
    name_ru: str | None = None
    name: str | None = None
    when: str | None = Field(default=None, max_length=500)
    layout: str | None = Field(default=None, max_length=500)
    positions: list[SpreadPosition] = Field(min_length=1, max_length=14)
    clarifier: bool = False
    force_reset: bool = False
    preserve_draws: bool = False
    preserved_draws: list[DrawInput] = Field(default_factory=list, max_length=14)

    @model_validator(mode="after")
    def positions_are_sequential(self):
        if [item.n for item in self.positions] != list(range(1, len(self.positions) + 1)):
            raise ValueError("Номера позиций должны идти подряд с единицы")
        if self.clarifier and len(self.positions) >= 14:
            raise ValueError("Уточняющая карта не помещается: максимум 14 карт всего")
        if not self.preserve_draws and self.preserved_draws:
            raise ValueError("Карты можно передавать только при включённом preserve_draws")
        if self.preserve_draws:
            if len({item.position_n for item in self.preserved_draws}) != len(
                self.preserved_draws
            ):
                raise ValueError("Номера сохраняемых карт не должны повторяться")
            if len({item.card_id for item in self.preserved_draws}) != len(
                self.preserved_draws
            ):
                raise ValueError("Сохраняемые карты не должны повторяться")
        return self


class RegeneratePositionMeaningInput(BaseModel):
    position_n: int = Field(ge=1, le=14)
    title: str = Field(min_length=2, max_length=100)
    spread_name: str | None = Field(default=None, max_length=120)


class RegenerateSpreadPositionsInput(BaseModel):
    name_ru: str = Field(min_length=1, max_length=120)
    positions: list[SpreadPosition] = Field(min_length=1, max_length=14)

    @model_validator(mode="after")
    def positions_are_sequential(self):
        if [item.n for item in self.positions] != list(range(1, len(self.positions) + 1)):
            raise ValueError("Номера позиций должны идти подряд с единицы")
        return self


class RegenerateSpreadDescriptionInput(BaseModel):
    name_ru: str = Field(min_length=1, max_length=120)
    positions: list[SpreadPosition] = Field(min_length=1, max_length=14)


class RegenerateFullSpreadInput(BaseModel):
    name_ru: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=5, max_length=500)
    positions: list[SpreadPosition] = Field(default_factory=list, max_length=14)


class DraftUpdate(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    structured: dict | None = None
    edit_tags: list[
        Literal[
            "meaning_error", "causal_overreach", "position_mismatch", "tone", "categorical_claim"
        ]
    ] = Field(default_factory=list, max_length=5)


class RegenerateInput(BaseModel):
    hint: str = Field(default="", max_length=1000)


class RewriteFieldInput(BaseModel):
    field: str = Field(min_length=1, max_length=80)
    tag: Literal["categorical_claim", "position_mismatch", "meaning_error", "causal_overreach"]


class MemoryPreference(BaseModel):
    enabled: bool


class RuntimeSettings(BaseModel):
    auto_send: bool = False
    critic_enabled: bool = False
    ollama_chat_model: str = Field(default="qwen3.5:9b", min_length=1, max_length=100)
    temperature: float = Field(default=0.35, ge=0, le=2)
    max_interpretation_chars: int = Field(default=2500, ge=300, le=10000)
    max_interpretation_tokens: int = Field(default=3072, ge=128, le=8192)
    max_spread_positions: int = Field(default=14, ge=1, le=14)
    enable_reversals: bool = False
    signature: str = Field(default="Расклад — повод для размышления, а не прогноз", max_length=200)
    default_deck: Literal["jane_austen"] = "jane_austen"


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/decks")
def get_decks(user: dict = Depends(lab_user), db: Session = Depends(get_db)):
    return {
        "items": [{"id": "jane_austen", "name": "Таро Джейн Остин"}],
        "default_deck": "jane_austen",
    }


@router.get("/catalog")
def get_catalog(deck: Literal["jane_austen"] = "jane_austen", user: dict = Depends(lab_user)):
    try:
        cards, spreads, _ = catalog(deck)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, "Колода не найдена") from exc
    from app.services.structured_reading import resolve_clarifier_position

    clarifier = resolve_clarifier_position(1)
    return {
        "deck": deck,
        "cards": cards,
        "spreads": [item for item in spreads if item.get("selectable", True)],
        "clarifier": {
            "title": clarifier["title"],
            "meaning": clarifier["meaning"],
        },
    }


@router.post("/requests")
async def create_request(
    body: NewRequest, user: dict = Depends(current_user), db: Session = Depends(get_db)
):
    tg = user["user"]
    deck_id = "jane_austen"
    if not body.question.strip() and not body.spread_id:
        raise HTTPException(422, "Укажите вопрос или готовый расклад")
    try:
        _, deck_spreads, _ = catalog(deck_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, "Неизвестная колода") from exc
    if body.spread_id and body.spread_id not in {
        s["id"] for s in deck_spreads if s.get("selectable", True)
    }:
        raise HTTPException(422, "Неизвестный расклад")
    selected_spread = next((s for s in deck_spreads if s["id"] == body.spread_id), None)
    timeframe = (body.timeframe or "").strip()
    if selected_spread and selected_spread.get("timeframe_required") and not timeframe:
        raise HTTPException(422, "Для этого расклада обязательно укажите срок")
    if selected_spread and timeframe:
        selected_spread = {**selected_spread, "timeframe": timeframe}
    existing = db.scalar(select(User).where(User.telegram_id == tg["id"]))
    if not existing:
        existing = User(
            telegram_id=tg["id"], first_name=tg.get("first_name", ""), username=tg.get("username")
        )
        db.add(existing)
        db.flush()
    if existing.is_blocked:
        raise HTTPException(403, "Доступ к сервису ограничен администратором")
    duplicate_query = select(TarotRequest).where(
        TarotRequest.user_id == existing.id,
        TarotRequest.question == body.question.strip(),
        TarotRequest.deck == deck_id,
        TarotRequest.topic == body.topic,
        TarotRequest.mode == ("existing" if body.spread_id else "custom"),
        TarotRequest.created_at >= datetime.now(UTC) - timedelta(seconds=90),
    )
    if body.spread_id:
        duplicate_query = duplicate_query.where(
            TarotRequest.spread_json["id"].as_string() == body.spread_id
        )
    duplicate = db.scalar(duplicate_query.order_by(TarotRequest.id.desc()))
    if duplicate:
        db.commit()
        return {
            "id": duplicate.id,
            "status": duplicate.status,
            "duplicate": True,
            "personalization_enabled": existing.personalization_enabled,
        }
    crisis = is_crisis(body.question)
    sensitive = is_sensitive(body.question)
    request = TarotRequest(
        user_id=existing.id,
        question=body.question.strip(),
        topic=body.topic,
        deck=deck_id,
        mode="existing" if body.spread_id else "custom",
        crisis_flag=crisis,
        sensitive_flag=sensitive,
    )
    db.add(request)
    db.flush()
    audit(db, "request_created", request.id, tg["id"])
    if sensitive:
        request.status = transition(request.status, RequestStatus.SENSITIVE_REVIEW).value
        request.failure_reason = (
            "Вопрос требует личного рассмотрения ведущим; автоматическая трактовка отключена."
        )
        if body.spread_id:
            request.spread_json = selected_spread
    elif body.spread_id:
        request.spread_json = selected_spread
        request.status = transition(request.status, RequestStatus.SPREAD_READY).value
    else:
        request.status = transition(request.status, RequestStatus.SPREAD_PENDING).value
        enqueue(
            db,
            "propose_spread",
            {
                "request_id": request.id,
                "question": request.question,
                "topic": request.topic,
                "deck": request.deck,
            },
        )
    request_id = request.id
    status = request.status
    db.commit()
    if body.spread_id and selected_spread:
        spread_title = selected_spread["name_ru"] + (f" · {timeframe}" if timeframe else "")
    else:
        spread_title = "Требует личного внимания ведущего" if sensitive else "Новая схема"
    await notify_new_request(
        request_id, tg.get("first_name", ""), body.question, spread_title, priority=sensitive
    )
    if sensitive:
        try:
            await send_client_message(
                tg["id"],
                "Спасибо, что рассказали об этом. Я не буду автоматически делать расклад по "
                "такому вопросу. Ваше сообщение передано ведущему лично; он сможет прочитать "
                "его и ответить вам сам. Если сейчас есть непосредственная опасность, "
                "обратитесь в местную экстренную службу или к человеку, которому доверяете.",
            )
        except Exception:
            log.exception("Could not send sensitive-request confirmation for %s", request_id)
    else:
        try:
            await send_client_message(
                tg["id"],
                f"Заявка №{request_id} принята. Статус: {status}. "
                "Когда таролог подготовит трактовку, она придёт сюда.",
            )
        except Exception:
            log.exception("Could not send request confirmation for %s", request_id)
    return {
        "id": request_id,
        "status": status,
        "requires_attention": sensitive,
        "personalization_enabled": existing.personalization_enabled,
    }


@router.get("/requests")
def my_requests(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    owner = db.scalar(select(User).where(User.telegram_id == user["user"]["id"]))
    if not owner:
        return []
    rows = db.scalars(
        select(TarotRequest)
        .where(TarotRequest.user_id == owner.id)
        .order_by(TarotRequest.id.desc())
    ).all()
    return [
        {
            "id": r.id,
            "status": r.status,
            "question": r.question,
            "spread_name": (r.spread_json or {}).get("name_ru")
            or (r.spread_json or {}).get("name", ""),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


def _personalization_history(
    db: Session,
    owner: User,
    exclude_request_id: int | None = None,
    *,
    include_disabled: bool = False,
):
    """Return a small, consent-bounded memory; never include questions or interpretation text."""
    if not owner.personalization_enabled and not include_disabled:
        return []
    query = select(TarotRequest).where(
        TarotRequest.user_id == owner.id,
        TarotRequest.status == RequestStatus.SENT.value,
    )
    if exclude_request_id is not None:
        query = query.where(TarotRequest.id != exclude_request_id)
    if owner.personalization_reset_at is not None:
        query = query.where(TarotRequest.created_at > owner.personalization_reset_at)
    rows = db.scalars(query.order_by(TarotRequest.created_at.desc()).limit(5)).all()
    result = []
    for previous in rows:
        previous_draws = db.scalars(
            select(Draw).where(Draw.request_id == previous.id).order_by(Draw.position_n)
        ).all()
        previous_feedback = db.scalar(select(Feedback).where(Feedback.request_id == previous.id))
        cards, _, _ = catalog(previous.deck or "jane_austen")
        card_names = {card["id"]: card["name_ru"] for card in cards}
        result.append(
            {
                "date": previous.created_at.date().isoformat(),
                "spread": (previous.spread_json or {}).get("name_ru")
                or (previous.spread_json or {}).get("name", "Свободный расклад"),
                "topic": previous.topic or "не указана",
                "cards": [
                    {
                        "card_id": draw.card_id,
                        "card_name": card_names.get(draw.card_id, draw.card_id),
                        "orientation": "reversed" if draw.reversed else "upright",
                    }
                    for draw in previous_draws
                ],
                "feedback": previous_feedback.rating if previous_feedback else "not_provided",
            }
        )
    return result


@router.get("/me/memory")
def get_my_memory(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    owner = db.scalar(select(User).where(User.telegram_id == user["user"]["id"]))
    if not owner:
        return {"enabled": True, "items": []}
    return {
        "enabled": owner.personalization_enabled,
        "items": _personalization_history(db, owner, include_disabled=True),
    }


@router.put("/me/memory")
def update_my_memory(
    body: MemoryPreference,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    telegram_user = user["user"]
    owner = db.scalar(select(User).where(User.telegram_id == telegram_user["id"]))
    if not owner:
        owner = User(
            telegram_id=telegram_user["id"],
            first_name=telegram_user.get("first_name", ""),
            username=telegram_user.get("username"),
        )
        db.add(owner)
        db.flush()
    if body.enabled and not owner.personalization_enabled:
        # Consent applies prospectively: earlier readings are not silently imported.
        owner.personalization_reset_at = datetime.now(UTC).replace(tzinfo=None)
    owner.personalization_enabled = body.enabled
    db.commit()
    return {
        "enabled": owner.personalization_enabled,
        "items": _personalization_history(db, owner, include_disabled=True),
    }


@router.delete("/me/memory")
def clear_my_memory(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    owner = db.scalar(select(User).where(User.telegram_id == user["user"]["id"]))
    if not owner:
        return {"cleared": True, "enabled": False, "items": []}
    owner.personalization_reset_at = datetime.now(UTC).replace(tzinfo=None)
    db.commit()
    return {"cleared": True, "enabled": owner.personalization_enabled, "items": []}


def forget_user_data(telegram_id: int, db: Session) -> None:
    owner = db.scalar(select(User).where(User.telegram_id == telegram_id))
    if not owner:
        return
    requests = db.scalars(select(TarotRequest).where(TarotRequest.user_id == owner.id)).all()
    request_ids = [item.id for item in requests]
    if request_ids:
        db.query(Feedback).filter(Feedback.request_id.in_(request_ids)).delete(
            synchronize_session=False
        )
        db.query(AuditLog).filter(AuditLog.request_id.in_(request_ids)).delete(
            synchronize_session=False
        )
        db.query(Interpretation).filter(Interpretation.request_id.in_(request_ids)).delete(
            synchronize_session=False
        )
        db.query(Draw).filter(Draw.request_id.in_(request_ids)).delete(synchronize_session=False)
        jobs = db.scalars(select(Job)).all()
        for job in jobs:
            if job.payload.get("request_id") in request_ids:
                db.delete(job)
        db.query(TarotRequest).filter(TarotRequest.id.in_(request_ids)).delete(
            synchronize_session=False
        )
    db.query(AuditLog).filter(AuditLog.actor_id == telegram_id).delete(synchronize_session=False)
    db.query(Feedback).filter(Feedback.user_id == owner.id).delete(synchronize_session=False)
    db.delete(owner)
    db.commit()


@router.delete("/me")
def forget_me(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    forget_user_data(user["user"]["id"], db)
    return {"deleted": True}


@router.get("/admin/requests")
def admin_requests(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    require_admin(user)
    rows = db.scalars(
        select(TarotRequest).order_by(TarotRequest.sensitive_flag.desc(), TarotRequest.id.desc())
    ).all()
    result = []
    for request in rows:
        owner = db.get(User, request.user_id)
        saved_draws = db.scalars(
            select(Draw).where(Draw.request_id == request.id).order_by(Draw.position_n)
        ).all()
        result.append(
            {
                "id": request.id,
                "status": request.status,
                "question": request.question,
                "client_name": owner.first_name if owner else "",
                "client_username": owner.username if owner else None,
                "client_telegram_id": owner.telegram_id if owner else None,
                "client_blocked": owner.is_blocked if owner else False,
                "spread": request.spread_json,
                "draws": [
                    {
                        "position_n": item.position_n,
                        "card_id": item.card_id,
                        "reversed": item.reversed,
                    }
                    for item in saved_draws
                ],
                "failure_reason": request.failure_reason,
                "sensitive_flag": request.sensitive_flag,
                "sensitive_reviewed": request.sensitive_reviewed,
            }
        )
    return result


@router.post("/admin/users/{telegram_id}/block")
def block_client(
    telegram_id: int,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    if telegram_id in get_settings().admins:
        raise HTTPException(409, "Нельзя заблокировать администратора")
    owner = db.scalar(select(User).where(User.telegram_id == telegram_id))
    if not owner:
        raise HTTPException(404, "Клиент не найден")
    owner.is_blocked = True
    audit(db, "client_blocked", None, user["user"]["id"])
    db.commit()
    return {"telegram_id": telegram_id, "is_blocked": True}


@router.post("/admin/users/{telegram_id}/unblock")
def unblock_client(
    telegram_id: int,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    owner = db.scalar(select(User).where(User.telegram_id == telegram_id))
    if not owner:
        raise HTTPException(404, "Клиент не найден")
    owner.is_blocked = False
    audit(db, "client_unblocked", None, user["user"]["id"])
    db.commit()
    return {"telegram_id": telegram_id, "is_blocked": False}


@router.put("/admin/requests/{request_id}/spread")
def approve_spread(
    request_id: int,
    spread: SpreadEdit,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request:
        raise HTTPException(404, "Заявка не найдена")
    if request.status == RequestStatus.INTERPRETING.value and _has_active_interpretation_job(
        db, request_id
    ):
        raise HTTPException(409, "Дождитесь завершения текущей генерации трактовки")
    previous_spread = request.spread_json or {}
    updated_spread = {
        **previous_spread,
        **spread.model_dump(
            exclude_none=True, exclude={"force_reset", "preserve_draws", "preserved_draws"}
        ),
        "positions": [item.model_dump() for item in spread.positions],
    }
    schema_fields = ("name_ru", "name", "when", "layout", "positions", "clarifier")
    schema_changed = spread.force_reset or any(
        previous_spread.get(field) != updated_spread.get(field) for field in schema_fields
    )
    old_expected = len((request.spread_json or {}).get("positions", [])) + int(
        bool((request.spread_json or {}).get("clarifier"))
    )
    new_expected = len(spread.positions) + int(bool(spread.clarifier))
    if request.status in {
        RequestStatus.SPREAD_PENDING.value,
        RequestStatus.SENSITIVE_REVIEW.value,
    }:
        request.status = transition(request.status, RequestStatus.SPREAD_READY).value
    elif request.status == RequestStatus.CARDS_PENDING.value:
        request.status = RequestStatus.SPREAD_READY.value
    elif request.status == RequestStatus.DRAFT_READY.value:
        if schema_changed:
            request.status = transition(request.status, RequestStatus.SPREAD_READY).value
    elif request.status != RequestStatus.SPREAD_READY.value:
        raise HTTPException(409, "Схему нельзя утвердить в текущем статусе")
    draws_reset = False
    preserved_draws_count = 0
    if schema_changed or old_expected != new_expected:
        if spread.preserve_draws:
            preserved_draws = spread.preserved_draws
            if any(item.position_n > new_expected for item in preserved_draws):
                raise HTTPException(
                    422, "Сохраняемая карта ссылается на позицию, которой нет в новой схеме"
                )
            valid_cards = {card["id"] for card in catalog(request.deck)[0]}
            if any(item.card_id not in valid_cards for item in preserved_draws):
                raise HTTPException(422, "Среди сохраняемых карт есть неизвестная карта")
            db.query(Draw).filter(Draw.request_id == request_id).delete()
            for item in preserved_draws:
                db.add(
                    Draw(
                        request_id=request_id,
                        position_n=item.position_n,
                        card_id=item.card_id,
                        reversed=item.reversed,
                    )
                )
            preserved_draws_count = len(preserved_draws)
            draws_reset = not preserved_draws
        else:
            db.query(Draw).filter(Draw.request_id == request_id).delete()
            draws_reset = True
    if schema_changed:
        db.query(Interpretation).filter(
            Interpretation.request_id == request_id,
            Interpretation.status == "draft",
        ).update({"status": "superseded"}, synchronize_session=False)
    request.spread_json = updated_spread
    audit(db, "spread_approved", request.id, user["user"]["id"])
    db.commit()
    return {
        "id": request.id,
        "status": request.status,
        "schema_changed": schema_changed,
        "draws_reset": draws_reset,
        "draws_preserved": preserved_draws_count,
    }


def _spread_generation_runtime(db: Session) -> dict:
    settings = get_settings()
    stored = db.get(Setting, "runtime")
    configured = stored.value if stored else {}
    return {
        "ollama_chat_model": configured.get("ollama_chat_model", settings.ollama_chat_model),
        "temperature": configured.get("temperature", settings.temperature),
        "max_interpretation_tokens": min(
            int(configured.get("max_interpretation_tokens", settings.max_interpretation_tokens)),
            1200,
        ),
    }


@router.post("/admin/requests/{request_id}/spread/position-meaning")
def regenerate_position_meaning(
    request_id: int,
    body: RegeneratePositionMeaningInput,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request or not request.spread_json:
        raise HTTPException(404, "Схема расклада не найдена")
    try:
        from app.services.ollama import generate_spread_position_meaning

        meaning = generate_spread_position_meaning(
            name_ru=body.spread_name
            or (request.spread_json or {}).get("name_ru")
            or (request.spread_json or {}).get("name")
            or "Пользовательская схема",
            position_title=body.title,
            question=request.question,
            runtime=_spread_generation_runtime(db),
        )
    except Exception as exc:
        log.exception("Could not generate spread position description for request %s", request_id)
        raise HTTPException(
            502, f"Не удалось сгенерировать описание позиции: {str(exc)[:180]}"
        ) from exc
    audit(
        db,
        f"spread_position_meaning_generated:{body.position_n}",
        request.id,
        user["user"]["id"],
    )
    db.commit()
    return {"position_n": body.position_n, "title": body.title, "meaning": meaning}


@router.post("/admin/requests/{request_id}/spread/regenerate-positions")
def regenerate_all_spread_positions(
    request_id: int,
    body: RegenerateSpreadPositionsInput,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request or not request.spread_json:
        raise HTTPException(404, "Схема расклада не найдена")
    try:
        from app.services.ollama import regenerate_spread_positions

        positions = regenerate_spread_positions(
            name_ru=body.name_ru,
            question=request.question,
            positions=[item.model_dump() for item in body.positions],
            runtime=_spread_generation_runtime(db),
        )
    except Exception as exc:
        log.exception("Could not regenerate spread positions for request %s", request_id)
        raise HTTPException(502, f"Не удалось перегенерировать схему: {str(exc)[:180]}") from exc
    audit(db, "spread_positions_regenerated", request.id, user["user"]["id"])
    db.commit()
    return {"positions": positions}


@router.post("/admin/requests/{request_id}/spread/description")
def regenerate_spread_description(
    request_id: int,
    body: RegenerateSpreadDescriptionInput,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request or not request.spread_json:
        raise HTTPException(404, "Схема расклада не найдена")
    try:
        from app.services.ollama import generate_spread_description as generate_description

        when = generate_description(
            name_ru=body.name_ru,
            question=request.question,
            positions=[item.model_dump() for item in body.positions],
            runtime=_spread_generation_runtime(db),
        )
    except Exception as exc:
        log.exception("Could not generate spread description for request %s", request_id)
        raise HTTPException(
            502, f"Не удалось сгенерировать описание схемы: {str(exc)[:180]}"
        ) from exc
    audit(db, "spread_description_generated", request.id, user["user"]["id"])
    db.commit()
    return {"when": when}


@router.post("/admin/requests/{request_id}/spread/regenerate-full")
def regenerate_full_spread_route(
    request_id: int,
    body: RegenerateFullSpreadInput,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request or not request.spread_json:
        raise HTTPException(404, "Схема расклада не найдена")
    try:
        from app.services.ollama import regenerate_full_spread

        positions = regenerate_full_spread(
            name_ru=body.name_ru,
            description=body.description,
            question=request.question,
            current_positions=[item.model_dump() for item in body.positions],
            runtime=_spread_generation_runtime(db),
        )
    except Exception as exc:
        log.exception("Could not regenerate full spread for request %s", request_id)
        raise HTTPException(502, f"Не удалось спроектировать схему: {str(exc)[:180]}") from exc
    audit(db, "spread_fully_regenerated", request.id, user["user"]["id"])
    db.commit()
    return {"positions": positions, "count": len(positions)}


@router.post("/admin/requests/{request_id}/sensitive-review")
def mark_sensitive_reviewed(
    request_id: int,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request:
        raise HTTPException(404, "Заявка не найдена")
    if not request.sensitive_flag:
        raise HTTPException(409, "Заявка не помечена как требующая личного внимания")
    request.sensitive_reviewed = True
    audit(db, "sensitive_question_reviewed", request.id, user["user"]["id"])
    db.commit()
    return {"id": request.id, "sensitive_reviewed": True}


@router.put("/admin/requests/{request_id}/cards")
def save_cards(
    request_id: int,
    draws: list[DrawInput],
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request or not request.spread_json:
        raise HTTPException(404, "Заявка или схема не найдена")
    if request.sensitive_flag and not request.sensitive_reviewed:
        raise HTTPException(409, "Сначала лично прочитайте вопрос и отметьте ручную проверку")
    if request.status not in {
        RequestStatus.SPREAD_READY.value,
        RequestStatus.CARDS_PENDING.value,
        RequestStatus.DRAFT_READY.value,
    }:
        raise HTTPException(409, "Сначала утвердите схему")
    expected_positions = len(request.spread_json["positions"]) + int(
        bool(request.spread_json.get("clarifier"))
    )
    if len(draws) != expected_positions or sorted(d.position_n for d in draws) != list(
        range(1, expected_positions + 1)
    ):
        raise HTTPException(422, "Для каждой позиции нужна ровно одна карта")
    cards = {c["id"] for c in catalog(request.deck)[0]}
    ids = [d.card_id for d in draws]
    if any(card_id not in cards for card_id in ids) or len(ids) != len(set(ids)):
        raise HTTPException(422, "Неизвестная или повторяющаяся карта")
    runtime = db.get(Setting, "runtime")
    reversals_enabled = (
        runtime.value.get("enable_reversals", False) if runtime else get_settings().enable_reversals
    )
    if any(d.reversed for d in draws) and not reversals_enabled:
        raise HTTPException(422, "Перевёрнутые карты отключены в настройках")
    db.query(Draw).filter(Draw.request_id == request_id).delete()
    for item in draws:
        db.add(
            Draw(
                request_id=request_id,
                position_n=item.position_n,
                card_id=item.card_id,
                reversed=item.reversed,
            )
        )
    if request.status == RequestStatus.SPREAD_READY.value:
        request.status = transition(request.status, RequestStatus.CARDS_PENDING).value
    elif request.status == RequestStatus.DRAFT_READY.value:
        request.status = transition(request.status, RequestStatus.SPREAD_READY).value
        request.status = transition(request.status, RequestStatus.CARDS_PENDING).value
    audit(db, "cards_saved", request.id, user["user"]["id"])
    db.commit()
    return {"id": request_id, "status": request.status}


@router.post("/admin/requests/{request_id}/cards/parse")
def parse_cards_from_line(
    request_id: int,
    body: CardLineInput,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request or not request.spread_json:
        raise HTTPException(404, "Заявка или схема не найдена")
    if request.sensitive_flag and not request.sensitive_reviewed:
        raise HTTPException(409, "Сначала лично прочитайте вопрос и отметьте ручную проверку")
    expected = len(request.spread_json.get("positions", [])) + int(
        bool(request.spread_json.get("clarifier"))
    )
    if expected < 1:
        raise HTTPException(409, "Сначала утвердите позиции расклада")
    cards, _, _ = catalog(request.deck)
    from app.services.card_line_parser import parse_card_line

    return parse_card_line(body.line, cards, expected)


@router.post("/admin/requests/{request_id}/interpret")
def start_interpretation(
    request_id: int, user: dict = Depends(current_user), db: Session = Depends(get_db)
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request:
        raise HTTPException(404, "Заявка не найдена")
    if not request.spread_json:
        raise HTTPException(409, "Сначала утвердите схему расклада")
    if request.sensitive_flag and not request.sensitive_reviewed:
        raise HTTPException(409, "Сначала лично прочитайте вопрос и отметьте ручную проверку")
    draws = db.scalars(
        select(Draw).where(Draw.request_id == request_id).order_by(Draw.position_n)
    ).all()
    if not draws:
        raise HTTPException(422, "Сначала внесите карты")
    if request.status == RequestStatus.INTERPRETING.value and _has_active_interpretation_job(
        db, request_id
    ):
        return {"id": request_id, "status": request.status, "already_queued": True}
    expected_positions = len(request.spread_json.get("positions", [])) + int(
        bool(request.spread_json.get("clarifier"))
    )
    if len(draws) != expected_positions or [item.position_n for item in draws] != list(
        range(1, expected_positions + 1)
    ):
        raise HTTPException(422, "Сначала сохраните по одной карте для каждой позиции")
    if request.status == RequestStatus.SPREAD_READY.value:
        request.status = transition(request.status, RequestStatus.CARDS_PENDING).value
    request.status = transition(request.status, RequestStatus.INTERPRETING).value
    enqueue(
        db,
        "interpret",
        _interpretation_job_payload(request, draws, db),
    )
    audit(db, "interpretation_started", request_id, user["user"]["id"])
    db.commit()
    return {"id": request_id, "status": request.status}


@router.post("/admin/requests/{request_id}/regenerate")
def regenerate_interpretation(
    request_id: int,
    body: RegenerateInput,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request:
        raise HTTPException(404, "Заявка не найдена")
    if not request.spread_json:
        raise HTTPException(409, "Сначала утвердите схему расклада")
    if request.sensitive_flag and not request.sensitive_reviewed:
        raise HTTPException(409, "Сначала лично прочитайте вопрос и отметьте ручную проверку")
    if request.status == RequestStatus.INTERPRETING.value and _has_active_interpretation_job(
        db, request_id
    ):
        return {"id": request_id, "status": request.status, "already_queued": True}
    draws = db.scalars(
        select(Draw).where(Draw.request_id == request_id).order_by(Draw.position_n)
    ).all()
    if not draws:
        raise HTTPException(422, "Сначала внесите карты")
    request.status = transition(request.status, RequestStatus.INTERPRETING).value
    enqueue(
        db,
        "interpret",
        _interpretation_job_payload(request, draws, db, hint=body.hint),
    )
    audit(db, "interpretation_regenerated", request_id, user["user"]["id"])
    db.commit()
    return {"id": request_id, "status": request.status}


@router.get("/admin/requests/{request_id}/interpretation")
def get_interpretation(
    request_id: int, user: dict = Depends(current_user), db: Session = Depends(get_db)
):
    require_admin(user)
    item = db.scalar(
        select(Interpretation)
        .where(
            Interpretation.request_id == request_id,
            Interpretation.status != "superseded",
        )
        .order_by(Interpretation.version.desc())
    )
    if not item:
        raise HTTPException(404, "Черновик пока не готов")
    return {
        "id": item.id,
        "version": item.version,
        "status": item.status,
        "text": item.text,
        "flags": [flag["message"] for flag in _visible_interpretation_flags(item.flag_details)],
        "flag_details": _visible_interpretation_flags(item.flag_details),
        "edit_tags": (item.edit_stats or {}).get("edit_tags", []),
        "structured": item.structured or {},
        "facts": item.facts or {},
        "diagnostic_trace": (item.metrics or {}).get("diagnostic_trace"),
    }


@router.post("/admin/requests/{request_id}/rewrite-field")
def rewrite_draft_field(
    request_id: int,
    body: RewriteFieldInput,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request or request.status != RequestStatus.DRAFT_READY.value:
        raise HTTPException(409, "Переписывать можно только готовый черновик")
    item = db.scalar(
        select(Interpretation)
        .where(Interpretation.request_id == request_id, Interpretation.status == "draft")
        .order_by(Interpretation.version.desc())
    )
    if not item or not item.structured or not item.facts:
        raise HTTPException(409, "Для этого черновика нет структурированных данных")
    field_text = ""
    field_context = {}
    if body.field.startswith("position_"):
        position_id = body.field.removeprefix("position_")
        position = next(
            (
                entry
                for entry in item.structured.get("positions", [])
                if entry.get("position_id") == position_id
            ),
            None,
        )
        facts_position = next(
            (
                entry
                for entry in item.facts.get("positions", [])
                if entry.get("position_id") == position_id
            ),
            None,
        )
        if not position or not facts_position:
            raise HTTPException(404, "Позиция не найдена")
        field_text = str(position.get("interpretation", ""))
        field_context = {
            **facts_position,
            "verified_meaning": facts_position.get("meaning", ""),
            "verified_keywords": facts_position.get("keywords", []),
        }
    elif body.field in {"synthesis", "advice"}:
        field_text = str(item.structured.get(body.field, ""))
        field_context = {
            "field": body.field,
            "positions": [
                {
                    **entry,
                    "verified_meaning": entry.get("meaning", ""),
                    "verified_keywords": entry.get("keywords", []),
                }
                for entry in item.facts.get("positions", [])
            ],
            "question": "",
        }
    else:
        raise HTTPException(422, "Недопустимое поле")
    if not field_text.strip():
        raise HTTPException(422, "Поле пустое")
    field_context = {**field_context, "question": request.question}
    stored = db.get(Setting, "runtime")
    configured = stored.value if stored else {}
    runtime = {
        "ollama_chat_model": configured.get("ollama_chat_model", get_settings().ollama_chat_model),
        "temperature": configured.get("temperature", get_settings().temperature),
        "max_interpretation_tokens": min(1200, configured.get("max_interpretation_tokens", 1200)),
        "ollama_num_ctx": 4096,
    }
    try:
        from app.services.structured_reading import rewrite_reading_field_by_tag

        proposal = rewrite_reading_field_by_tag(field_text, body.tag, field_context, runtime)
    except Exception as exc:
        log.exception("Manual field rewrite failed for request %s", request_id)
        raise HTTPException(502, "Не удалось получить вариант переписывания") from exc
    audit(db, "draft_field_rewrite_proposed", request_id, user["user"]["id"])
    db.commit()
    return {"field": body.field, "tag": body.tag, "before": field_text, "proposed": proposal}


@router.get("/admin/stats/edits")
def get_edit_statistics(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    require_admin(user)
    items = db.scalars(
        select(Interpretation)
        .where(Interpretation.status == "sent", Interpretation.edit_stats.is_not(None))
        .order_by(Interpretation.id.desc())
    ).all()
    result_items = []
    for item in items:
        stats = item.edit_stats or {}
        result_items.append({"request_id": item.request_id, "version": item.version, **stats})
    return {"items": result_items}


@router.put("/admin/requests/{request_id}/draft")
def update_draft(
    request_id: int,
    body: DraftUpdate,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request:
        raise HTTPException(404, "Заявка не найдена")
    if request.status != RequestStatus.DRAFT_READY.value:
        raise HTTPException(409, "Изменять можно только готовый черновик")
    item = db.scalar(
        select(Interpretation)
        .where(Interpretation.request_id == request_id, Interpretation.status == "draft")
        .order_by(Interpretation.version.desc())
    )
    if not item:
        raise HTTPException(409, "Активный черновик не найден или уже отправлен")
    runtime = db.get(Setting, "runtime")
    max_chars = (
        runtime.value.get("max_interpretation_chars", get_settings().max_interpretation_chars)
        if runtime
        else get_settings().max_interpretation_chars
    )
    previous_text = item.text
    try:
        synced_structured = _structured_prose_from_rendered_text(
            body.text, item.facts or {}, item.structured or {}
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if synced_structured is not None:
        if body.structured is not None:
            incoming_snapshot = _structured_prose_snapshot(body.structured)
            current_snapshot = _structured_prose_snapshot(item.structured)
            synced_snapshot = _structured_prose_snapshot(synced_structured)
            if incoming_snapshot != current_snapshot and incoming_snapshot != synced_snapshot:
                raise HTTPException(
                    422,
                    "Структурированные поля не совпадают с видимым текстом. "
                    "Обновите черновик и повторите сохранение.",
                )
        # The complete text shown to the administrator is the delivery source of
        # truth. Keep the structured copy used by dynamic validators in sync with it.
        item.structured = synced_structured
    elif body.structured and item.structured:
        # Compatibility path for legacy drafts that predate rendered position facts.
        legacy_structured = deepcopy(item.structured)
        incoming_positions = {
            entry.get("position_id"): entry
            for entry in body.structured.get("positions", [])
            if isinstance(entry, dict)
        }
        for entry in legacy_structured.get("positions", []):
            candidate = incoming_positions.get(entry.get("position_id"), {}).get("interpretation")
            if isinstance(candidate, str) and candidate.strip() and len(candidate) <= 700:
                entry["interpretation"] = candidate.strip()
        for key, limit in (("synthesis", 900), ("advice", 400)):
            candidate = body.structured.get(key)
            if isinstance(candidate, str) and candidate.strip() and len(candidate) <= limit:
                legacy_structured[key] = candidate.strip()
        item.structured = legacy_structured
    item.text = body.text
    item.edit_stats = {**(item.edit_stats or {}), "edit_tags": body.edit_tags}
    if body.text != previous_text:
        item.telegram_html = None
    from app.services.reading_facts_reference import (
        supported_names_for_cards,
        validate_manual_text,
    )

    drawn_card_ids = db.scalars(select(Draw.card_id).where(Draw.request_id == request_id)).all()
    allowed_names = supported_names_for_cards(drawn_card_ids, request.deck) if request else set()

    dynamic_review_codes = {
        "position_alignment",
        "person_state_qualification",
        "forecast_certainty",
        "position_contract_mismatch",
        "synthesis_causal_overreach",
        "foreign_script_contamination",
        "russian_language_quality",
    }
    structured_positions = (
        item.structured.get("positions") if isinstance(item.structured, dict) else None
    )
    facts_positions = item.facts.get("positions") if isinstance(item.facts, dict) else None
    has_structured_validation_context = bool(
        isinstance(structured_positions, list)
        and structured_positions
        and isinstance(facts_positions, list)
        and facts_positions
        and all(
            isinstance(entry, dict) and entry.get("position_id") for entry in structured_positions
        )
        and all(
            isinstance(entry, dict) and entry.get("position_id") for entry in facts_positions
        )
    )
    preserved_flags = [
        flag
        for flag in (item.flag_details or [])
        if not (has_structured_validation_context and flag.get("code") in dynamic_review_codes)
    ]
    item.flag_details = validate_manual_text(
        body.text,
        max_chars,
        preserved_flags,
        previous_text=previous_text,
        allowed_names=allowed_names,
    )
    if has_structured_validation_context:
        validation_structured = item.structured
        assert isinstance(validation_structured, dict)
        validation_facts = item.facts
        assert isinstance(validation_facts, dict)
        from app.services.reading_validation import (
            validate_auxiliary_future_promises,
            validate_forecast_certainty,
            validate_person_state_qualification,
            validate_position_alignment,
            validate_position_contract_conflicts,
            validate_prose_language_integrity,
            validate_synthesis_causal_overreach,
        )

        position_answers = validation_structured.get("positions", [])
        current_flags: list[dict] = []
        if position_answers and all(
            entry.get("position_id") and "position_fit" in entry for entry in position_answers
        ):
            current_flags.extend(
                {
                    "severity": "review",
                    "code": "position_alignment",
                    "where": "positions",
                    "detail": detail,
                    "message": detail,
                }
                for detail in validate_position_alignment(position_answers, validation_facts)
            )
        current_flags.extend(
            {
                "severity": "review",
                "code": "person_state_qualification",
                "where": f"position_{issue['position_id']}",
                "detail": issue["reason"],
                "message": issue["reason"],
            }
            for issue in validate_person_state_qualification(position_answers, validation_facts)
        )
        current_flags.extend(
            {
                "severity": "review",
                "code": "forecast_certainty",
                "where": f"position_{issue['position_id']}",
                "detail": issue["reason"],
                "message": issue["reason"],
            }
            for issue in validate_forecast_certainty(position_answers, validation_facts)
        )
        current_flags.extend(
            {
                "severity": "review",
                "code": "forecast_certainty",
                "where": issue["field"],
                "detail": issue["reason"],
                "message": issue["reason"],
            }
            for issue in validate_auxiliary_future_promises(
                {
                    "synthesis": validation_structured.get("synthesis", ""),
                    "advice": validation_structured.get("advice", ""),
                }
            )
        )
        current_flags.extend(
            {
                "severity": "blocker",
                "code": "position_contract_mismatch",
                "where": f"position_{issue['position_id']}",
                "detail": issue["reason"],
                "message": issue["reason"],
            }
            for issue in validate_position_contract_conflicts(position_answers, validation_facts)
        )
        language_fields = {
            **{
                f"position_{entry['position_id']}": str(entry.get("interpretation", ""))
                for entry in position_answers
                if isinstance(entry, dict) and entry.get("position_id")
            },
            "synthesis": str(validation_structured.get("synthesis", "")),
            "advice": str(validation_structured.get("advice", "")),
        }
        current_flags.extend(
            {
                "severity": issue["severity"],
                "code": issue["code"],
                "where": issue["field"],
                "detail": issue["reason"],
                "message": issue["reason"],
            }
            for issue in validate_prose_language_integrity(language_fields)
        )
        current_flags.extend(
            {
                "severity": "blocker",
                "code": "synthesis_causal_overreach",
                "where": "synthesis",
                "detail": issue["reason"],
                "message": issue["reason"],
            }
            for issue in validate_synthesis_causal_overreach(
                str(validation_structured.get("synthesis", ""))
            )
        )
        item.flag_details.extend(current_flags)
    else:
        item.flag_details.extend(
            flag
            for flag in preserved_flags
            if flag.get("severity") == "blocker"
            and flag.get("code") in dynamic_review_codes
        )
    item.flags = [flag["message"] for flag in _visible_interpretation_flags(item.flag_details)]
    audit(db, "draft_updated", request_id, user["user"]["id"])
    db.commit()
    return {
        "saved": True,
        "flags": item.flags,
        "flag_details": _visible_interpretation_flags(item.flag_details),
    }


@router.post("/admin/requests/{request_id}/send")
async def send_interpretation(
    request_id: int,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request or request.status != RequestStatus.DRAFT_READY.value:
        raise HTTPException(409, "Нет готового черновика")
    item = db.scalar(
        select(Interpretation)
        .where(Interpretation.request_id == request_id)
        .order_by(Interpretation.version.desc())
    )
    owner = db.get(User, request.user_id)
    if not item or not owner:
        raise HTTPException(404, "Черновик или клиент не найден")
    if any(flag.get("severity") == "blocker" for flag in item.flag_details or []):
        raise HTTPException(
            409, "Сначала исправьте блокирующие замечания или перегенерируйте черновик"
        )
    try:
        await send_client_message(
            owner.telegram_id,
            item.text,
            html_chunks=item.telegram_html,
            reply_markup=feedback_keyboard(request_id),
        )
    except Exception as exc:
        request.failure_reason = (
            "Не удалось отправить сообщение: пользователь мог заблокировать бота"
        )
        audit(db, "delivery_failed", request_id, user["user"]["id"])
        db.commit()
        await notify_admin_failure(request_id, request.failure_reason)
        raise HTTPException(502, "Telegram не принял сообщение") from exc
    item.edit_stats = {
        **build_edit_stats(
            item.generated_text or item.text,
            item.text,
            generated_positions=(item.metrics or {}).get("generated_position_texts"),
            structured=item.structured,
        ),
        "edit_tags": (item.edit_stats or {}).get("edit_tags", []),
    }
    item.status = "sent"
    request.status = transition(request.status, RequestStatus.SENT).value
    audit(db, "interpretation_sent", request_id, user["user"]["id"])
    db.commit()
    return {"id": request_id, "status": request.status}


@router.get("/requests/{request_id}/interpretation")
def client_interpretation(
    request_id: int,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    owner = db.scalar(select(User).where(User.telegram_id == user["user"]["id"]))
    request = db.get(TarotRequest, request_id)
    if not owner or not request or request.user_id != owner.id:
        raise HTTPException(404, "Заявка не найдена")
    if request.status != RequestStatus.SENT.value:
        raise HTTPException(404, "Трактовка пока не отправлена")
    item = db.scalar(
        select(Interpretation)
        .where(Interpretation.request_id == request_id)
        .order_by(Interpretation.version.desc())
    )
    return {"text": item.text if item else ""}


@router.post("/admin/requests/{request_id}/reject")
def reject_request(
    request_id: int,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    request = db.get(TarotRequest, request_id)
    if not request:
        raise HTTPException(404, "Заявка не найдена")
    request.status = transition(request.status, RequestStatus.REJECTED).value
    audit(db, "request_rejected", request_id, user["user"]["id"])
    db.commit()
    return {"id": request_id, "status": request.status}


@router.get("/admin/settings")
def get_admin_settings(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    require_admin(user)
    stored = db.get(Setting, "runtime")
    defaults = RuntimeSettings(
        auto_send=get_settings().auto_send,
        critic_enabled=False,
        ollama_chat_model=get_settings().ollama_chat_model,
        temperature=get_settings().structured_reading_temperature,
        max_interpretation_chars=get_settings().max_interpretation_chars,
        max_interpretation_tokens=get_settings().max_interpretation_tokens,
        max_spread_positions=get_settings().max_spread_positions,
        enable_reversals=get_settings().enable_reversals,
        default_deck="jane_austen",
    )
    return {
        **(stored.value if stored else defaults.model_dump()),
        "default_deck": "jane_austen",
        "critic_enabled": False,
        "auto_send": False,
    }


@router.put("/admin/settings")
def update_admin_settings(
    body: RuntimeSettings,
    user: dict = Depends(current_user),
    db: Session = Depends(get_db),
):
    require_admin(user)
    body.auto_send = False
    body.critic_enabled = False
    stored = db.get(Setting, "runtime")
    body.default_deck = "jane_austen"
    if stored:
        stored.value = body.model_dump()
    else:
        db.add(Setting(key="runtime", value=body.model_dump()))
    audit(db, "settings_updated", actor_id=user["user"]["id"])
    db.commit()
    return body.model_dump()


@router.get("/lab/available")
def lab_available(request: Request):
    settings = get_settings()
    return {"available": bool(settings.lab_local_test_mode and _is_local_lab_request(request))}


@router.post("/admin/lab/reading")
def run_reading_lab(
    body: LabReadingInput,
    user: dict = Depends(lab_user),
    db: Session = Depends(get_db),
):
    """Run a local structured experiment and append its diagnostics to the private lab log."""
    if is_crisis(body.question):
        raise HTTPException(422, "Кризисные вопросы нельзя отправлять в экспериментальный расклад")
    try:
        catalog(body.deck)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, "Колода не найдена") from exc
    stored = db.get(Setting, "runtime")
    runtime = stored.value if stored else {}
    runtime = {
        "ollama_chat_model": runtime.get("ollama_chat_model", get_settings().ollama_chat_model),
        "critic_enabled": False,
        "temperature": get_settings().structured_reading_temperature,
        "max_interpretation_tokens": runtime.get(
            "max_interpretation_tokens", get_settings().max_interpretation_tokens
        ),
        "max_interpretation_chars": runtime.get(
            "max_interpretation_chars", get_settings().max_interpretation_chars
        ),
    }
    if runtime["critic_enabled"]:
        runtime["ollama_audit_model"] = runtime.get(
            "ollama_audit_model", get_settings().ollama_audit_model
        )
    lab_request = {
        "question": body.question.strip(),
        "deck": body.deck,
        "spread_id": body.spread_id,
        "draws": [item.model_dump() for item in body.draws],
        "clarifier": body.clarifier,
        "runtime_settings": runtime,
    }
    try:
        from app.services.structured_reading import interpret_structured_reading

        result = interpret_structured_reading(lab_request)
    except Exception as exc:
        log.exception("Experimental structured reading failed")
        try:
            append_lab_run(
                lab_request,
                {"status": "error", "error_type": type(exc).__name__, "error": str(exc)[:1000]},
            )
        except Exception:
            log.exception("Could not append failed experimental lab run log")
        detail = f"Не удалось получить структурированную трактовку: {str(exc)[:240]}"
        raise HTTPException(502, detail) from exc
    raw_model_responses = result.pop("raw_model_responses", [])
    try:
        result["run_id"] = append_lab_run(
            lab_request, {**result, "raw_model_responses": raw_model_responses}
        )
    except Exception:
        log.exception("Could not append experimental lab run log")
    return result


@router.get("/worker/jobs", dependencies=[Depends(worker_auth)])
async def next_job(db: Session = Depends(get_db)):
    settings = get_settings()
    expired_jobs = fail_expired_jobs(db, settings.worker_lease_seconds)
    failed_requests: list[TarotRequest] = []
    active_jobs = db.scalars(select(Job).where(Job.status.in_(["queued", "running"]))).all()
    active_request_ids = {
        active.payload.get("request_id")
        for active in active_jobs
        if active.payload.get("request_id") is not None
    }
    for expired_job in expired_jobs:
        request = db.get(TarotRequest, expired_job.payload.get("request_id"))
        if (
            request
            and request.id not in active_request_ids
            and request.status
            in {
                RequestStatus.SPREAD_PENDING.value,
                RequestStatus.INTERPRETING.value,
            }
        ):
            request.status = transition(request.status, RequestStatus.FAILED).value
            request.failure_reason = expired_job.last_error
            audit(db, "job_failed", request.id)
            failed_requests.append(request)
    if expired_jobs:
        db.commit()
        for request in failed_requests:
            await notify_admin_failure(request.id, request.failure_reason or "Worker task failed")

    job = claim(db, settings.worker_lease_seconds)
    if not job:
        db.commit()
        return None
    payload = dict(job.payload)
    if job.type == "interpret":
        request = db.get(TarotRequest, payload["request_id"])
        owner = db.get(User, request.user_id) if request else None
        draws = (
            db.scalars(
                select(Draw).where(Draw.request_id == request.id).order_by(Draw.position_n)
            ).all()
            if request
            else []
        )
        positions = list((request.spread_json or {}).get("positions", [])) if request else []
        clarifier = bool((request.spread_json or {}).get("clarifier")) if request else False
        if clarifier:
            from app.services.structured_reading import resolve_clarifier_position

            positions.append(resolve_clarifier_position(len(positions) + 1))
        payload.update(
            {
                "question": request.question if request else "",
                "first_name": owner.first_name if owner else "",
                "deck": request.deck if request else "jane_austen",
                "spread": request.spread_json if request else {},
                "spread_id": (
                    (request.spread_json or {}).get("id")
                    or (request.spread_json or {}).get("spread_id")
                )
                if request
                else None,
                "clarifier": clarifier,
                "positions": positions,
                "draws": [
                    {
                        "position_n": d.position_n,
                        "card_id": d.card_id,
                        "reversed": d.reversed,
                        "position_title": positions[d.position_n - 1]["title"]
                        if d.position_n <= len(positions)
                        else f"Позиция {d.position_n}",
                    }
                    for d in draws
                ],
            }
        )
        if owner and request is not None and owner.personalization_enabled:
            history_query = select(TarotRequest).where(
                TarotRequest.user_id == owner.id,
                TarotRequest.id != request.id,
                TarotRequest.status == RequestStatus.SENT.value,
            )
            if owner.personalization_reset_at is not None:
                history_query = history_query.where(
                    TarotRequest.created_at > owner.personalization_reset_at
                )
            history_rows = db.scalars(
                history_query.order_by(TarotRequest.created_at.desc()).limit(5)
            ).all()
            history = []
            for previous in history_rows:
                previous_draws = db.scalars(
                    select(Draw).where(Draw.request_id == previous.id).order_by(Draw.position_n)
                ).all()
                previous_feedback = db.scalar(
                    select(Feedback).where(Feedback.request_id == previous.id)
                )
                history.append(
                    {
                        "date": previous.created_at.date().isoformat(),
                        "spread": (previous.spread_json or {}).get("name_ru")
                        or (previous.spread_json or {}).get("name", "Свободный расклад"),
                        "topic": previous.topic or "не указана",
                        "cards": [
                            {
                                "card_id": draw.card_id,
                                "orientation": "reversed" if draw.reversed else "upright",
                            }
                            for draw in previous_draws
                        ],
                        "feedback": (
                            previous_feedback.rating if previous_feedback else "not_provided"
                        ),
                    }
                )
            payload["personalization_enabled"] = True
            payload["personalization_history"] = history
    runtime = db.get(Setting, "runtime")
    if runtime:
        payload["runtime_settings"] = runtime.value
    result = {"id": job.id, "type": job.type, "payload": payload, "attempts": job.attempts}
    db.commit()
    return result


@router.post("/worker/jobs/{job_id}/complete", dependencies=[Depends(worker_auth)])
async def complete_job(job_id: int, body: CompleteJob, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job or job.status != "running":
        raise HTTPException(404, "Активная задача не найдена")
    if job.attempts != body.attempts:
        raise HTTPException(409, "Lease задачи уже передан другому запуску worker")
    request = db.get(TarotRequest, job.payload.get("request_id"))
    if body.error:
        job.last_error = body.error[:1000]
        job.status = "failed" if job.attempts >= 3 else "queued"
        if job.status == "queued":
            job.available_at = datetime.now(UTC) + timedelta(seconds=2**job.attempts)
        elif request:
            request.status = transition(request.status, RequestStatus.FAILED).value
            request.failure_reason = (
                f"Ошибка фоновой задачи: {(job.last_error or 'неизвестно')[:500]}"
            )
            audit(db, "job_failed", request.id)
    else:
        job.status = "done"
        if request and job.type == "propose_spread":
            request.spread_json = body.result["spread"]
            request.failure_reason = "; ".join(body.result.get("flags", [])) or None
            request.status = transition(request.status, RequestStatus.SPREAD_READY).value
        elif request and job.type == "interpret":
            version = (
                db.scalar(
                    select(func.max(Interpretation.version)).where(
                        Interpretation.request_id == request.id
                    )
                )
                or 0
            ) + 1
            db.add(
                Interpretation(
                    request_id=request.id,
                    version=version,
                    text=body.result["text"],
                    generated_text=body.result["text"],
                    model=body.result.get("model", "mock"),
                    pipeline=body.result.get("pipeline", "legacy"),
                    structured=body.result.get("structured"),
                    facts=body.result.get("facts"),
                    metrics={
                        **(body.result.get("metrics") or {}),
                        **(
                            {
                                "generated_position_texts": {
                                    entry.get("position_id"): entry.get("interpretation", "")
                                    for entry in (body.result.get("structured") or {}).get(
                                        "positions", []
                                    )
                                    if entry.get("position_id")
                                }
                            }
                            if any(
                                entry.get("position_id")
                                for entry in (body.result.get("structured") or {}).get(
                                    "positions", []
                                )
                            )
                            else {}
                        ),
                    },
                    telegram_html=body.result.get("telegram_html"),
                    flag_details=body.result.get("flag_details", []),
                    flags=body.result.get("flags", []),
                )
            )
            request.status = transition(request.status, RequestStatus.DRAFT_READY).value
    db.commit()
    # Delivery is deliberately manual while the structured pipeline is under evaluation.
    auto_send = False
    if body.error and job.status == "failed" and request:
        await notify_admin_failure(request.id, request.failure_reason or "Ошибка фоновой задачи")
    if (
        not body.error
        and job.type == "interpret"
        and request
        and not request.sensitive_flag
        and auto_send
        and not body.result.get("flags")
    ):
        item = db.scalar(
            select(Interpretation)
            .where(Interpretation.request_id == request.id)
            .order_by(Interpretation.version.desc())
        )
        owner = db.get(User, request.user_id)
        if item and owner:
            try:
                await send_client_message(
                    owner.telegram_id, item.text, html_chunks=item.telegram_html
                )
                item.edit_stats = build_edit_stats(
                    item.generated_text or item.text,
                    item.text,
                    generated_positions=(item.metrics or {}).get("generated_position_texts"),
                    structured=item.structured,
                )
                item.status = "sent"
                request.status = transition(request.status, RequestStatus.SENT).value
                db.commit()
            except Exception:
                log.exception("Auto-send failed for request %s", request.id)
                request.failure_reason = "Автоотправка не удалась; проверьте черновик вручную"
                audit(db, "auto_delivery_failed", request.id)
                db.commit()
                await notify_admin_failure(request.id, request.failure_reason)
    return {"status": job.status}
