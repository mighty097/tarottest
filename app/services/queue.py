from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db import Job


def enqueue(db: Session, job_type: str, payload: dict) -> Job:
    job = Job(type=job_type, payload=payload)
    db.add(job)
    db.flush()
    return job


def claim(db: Session, lease_seconds: int = 180) -> Job | None:
    now = datetime.now(UTC)
    stale = now - timedelta(seconds=lease_seconds)
    job = db.scalar(
        select(Job)
        .where(
            or_(Job.status == "queued", (Job.status == "running") & (Job.locked_at < stale)),
            Job.available_at <= now,
        )
        .order_by(Job.id)
        .with_for_update(skip_locked=True)
        .limit(1)
    )
    if job:
        job.status, job.locked_at = "running", now
        job.attempts += 1
        db.flush()
    return job
