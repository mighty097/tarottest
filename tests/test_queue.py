from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db import Base
from app.services.queue import claim, enqueue


def test_job_lease_allows_reclaim_after_worker_disappears():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        job = enqueue(db, "propose_spread", {"request_id": 9})
        db.commit()
        first = claim(db, lease_seconds=60)
        assert first is not None and first.id == job.id and first.attempts == 1
        db.commit()
        assert claim(db, lease_seconds=60) is None
        first.locked_at = datetime.now(UTC) - timedelta(minutes=5)
        db.commit()
        second = claim(db, lease_seconds=60)
        assert second is not None and second.id == job.id and second.attempts == 2
    engine.dispose()
