import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import get_settings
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


production = get_settings().app_env == "production"
app = FastAPI(
    title="Jane Austen Tarot API",
    version="0.1.0",
    lifespan=lifespan,
    docs_url=None if production else "/docs",
    redoc_url=None if production else "/redoc",
    openapi_url=None if production else "/openapi.json",
)
app.include_router(router, prefix="/api")
if get_settings().miniapp_origin:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[get_settings().miniapp_origin],
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Telegram-Init-Data", "Authorization"],
        allow_private_network=True,
    )

miniapp_dist = Path(__file__).resolve().parents[1] / "miniapp" / "dist"
if miniapp_dist.exists():
    app.mount("/", StaticFiles(directory=miniapp_dist, html=True), name="miniapp")
