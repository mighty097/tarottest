from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from app.db import Job

MAX_JOB_ATTEMPTS = 3


def enqueue(db: Session, job_type: str, payload: dict) -> Job:
    job = Job(type=job_type, payload=payload)
    db.add(job)
    db.flush()
    return job


def claim(db: Session, lease_seconds: int = 180) -> Job | None:
    now = datetime.now(UTC)
    stale = now - timedelta(seconds=lease_seconds)
    candidate_id = (
        select(Job)
        .where(
            or_(Job.status == "queued", (Job.status == "running") & (Job.locked_at < stale)),
            Job.available_at <= now,
            Job.attempts < MAX_JOB_ATTEMPTS,
        )
        .order_by(Job.id)
        .with_for_update(skip_locked=True)
        .limit(1)
        .with_only_columns(Job.id)
        .scalar_subquery()
    )
    claimed_id = db.execute(
        update(Job)
        .where(
            Job.id == candidate_id,
            or_(Job.status == "queued", (Job.status == "running") & (Job.locked_at < stale)),
            Job.available_at <= now,
            Job.attempts < MAX_JOB_ATTEMPTS,
        )
        .values(status="running", locked_at=now, attempts=Job.attempts + 1)
        .returning(Job.id)
    ).scalar_one_or_none()
    if claimed_id is None:
        return None
    job = db.get(Job, claimed_id)
    if job is not None:
        db.refresh(job)
    return job


def fail_expired_jobs(db: Session, lease_seconds: int = 180) -> list[Job]:
    """Fail jobs whose final worker lease expired without a completion callback."""
    stale = datetime.now(UTC) - timedelta(seconds=lease_seconds)
    jobs = db.scalars(
        select(Job).where(
            Job.status == "running",
            Job.locked_at < stale,
            Job.attempts >= MAX_JOB_ATTEMPTS,
        )
    ).all()
    for job in jobs:
        job.status = "failed"
        job.last_error = f"Worker lease expired after {MAX_JOB_ATTEMPTS} attempts"
    return list(jobs)
