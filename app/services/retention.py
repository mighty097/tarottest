from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from app.core.config import get_settings
from app.db import AuditLog, Draw, Feedback, Interpretation, Job, SessionLocal, TarotRequest, User


def cleanup_expired_records() -> int:
    cutoff = (datetime.now(UTC) - timedelta(days=get_settings().data_retention_days)).replace(
        tzinfo=None
    )
    deleted = 0
    with SessionLocal() as db:
        expired = db.scalars(select(TarotRequest).where(TarotRequest.created_at < cutoff)).all()
        request_ids = {item.id for item in expired}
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
            db.query(Draw).filter(Draw.request_id.in_(request_ids)).delete(
                synchronize_session=False
            )
            for job in db.scalars(select(Job)).all():
                if job.payload.get("request_id") in request_ids:
                    db.delete(job)
            db.query(TarotRequest).filter(TarotRequest.id.in_(request_ids)).delete(
                synchronize_session=False
            )
            deleted += len(request_ids)
        owners = db.scalars(select(User)).all()
        for owner in owners:
            remaining = db.scalar(
                select(TarotRequest.id).where(TarotRequest.user_id == owner.id).limit(1)
            )
            if not remaining and owner.created_at < cutoff:
                db.delete(owner)
        db.commit()
    return deleted
