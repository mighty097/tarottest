from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db import Base, Draw, Feedback, Interpretation, Job, TarotRequest, User


def test_retention_deletes_expired_request_data(tmp_path, monkeypatch):
    from app.core.config import get_settings
    from app.services import retention

    engine = create_engine(f"sqlite:///{tmp_path / 'retention.sqlite3'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(retention, "SessionLocal", factory)
    monkeypatch.setattr(get_settings(), "data_retention_days", 30)
    with factory() as db:
        owner = User(telegram_id=555, first_name="Old")
        db.add(owner)
        db.flush()
        owner.created_at = datetime.now(UTC) - timedelta(days=40)
        request = TarotRequest(user_id=owner.id, question="old", status="sent")
        db.add(request)
        db.flush()
        request.created_at = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=40)
        db.add(Draw(request_id=request.id, position_n=1, card_id="card"))
        db.add(Interpretation(request_id=request.id, version=1, text="text"))
        db.add(Feedback(request_id=request.id, user_id=owner.id, rating="matched"))
        db.add(Job(type="interpret", payload={"request_id": request.id}, status="done"))
        db.commit()
    deleted = retention.cleanup_expired_records()
    with factory() as db:
        assert deleted == 1
        assert db.scalar(select(TarotRequest.id)) is None
        assert db.scalar(select(Draw.id)) is None
        assert db.scalar(select(Interpretation.id)) is None
        assert db.scalar(select(Feedback.id)) is None
        assert db.scalar(select(Job.id)) is None
        assert db.scalar(select(User.id)) is None
    engine.dispose()
