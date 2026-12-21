import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.services.retention import cleanup_expired_records

log = logging.getLogger(__name__)


async def retention_loop() -> None:
    while True:
        try:
            await asyncio.to_thread(cleanup_expired_records)
        except Exception:
            log.exception("Retention cleanup failed")
        await asyncio.sleep(86400)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = None
    if not getattr(_app.state, "disable_retention", False):
        task = asyncio.create_task(retention_loop())
    try:
        yield
    finally:
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="Jane Austen Tarot API", version="0.1.0", lifespan=lifespan)
app.include_router(router, prefix="/api")

miniapp_dist = Path(__file__).resolve().parents[1] / "miniapp" / "dist"
if miniapp_dist.exists():
    app.mount("/", StaticFiles(directory=miniapp_dist, html=True), name="miniapp")
