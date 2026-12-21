import asyncio
import logging

import httpx

from app.core.config import get_settings
from app.worker.engine import interpret_result, propose_spread

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tarot-worker")


async def run() -> None:
    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.worker_token}"}
    async with httpx.AsyncClient(
        base_url=f"{settings.backend_url.rstrip('/')}/api", headers=headers, timeout=30
    ) as client:
        while True:
            try:
                response = await client.get("/worker/jobs")
                response.raise_for_status()
                job = response.json()
                if not job:
                    await asyncio.sleep(settings.worker_poll_seconds)
                    continue
                try:
                    payload = job["payload"]
                    if job["type"] == "propose_spread":
                        spread, flags = propose_spread(
                            payload["question"],
                            payload.get("topic"),
                            settings.mock_llm,
                            payload.get("runtime_settings"),
                            payload.get("deck", "jane_austen"),
                        )
                        result = {"spread": spread, "flags": flags}
                    elif job["type"] == "interpret":
                        result = interpret_result(payload, settings.mock_llm)
                    else:
                        raise ValueError(f"Unknown job type: {job['type']}")
                    completed = await client.post(
                        f"/worker/jobs/{job['id']}/complete",
                        json={"attempts": job["attempts"], "result": result},
                    )
                    completed.raise_for_status()
                except Exception as exc:
                    log.exception("Job %s failed", job["id"])
                    failed = await client.post(
                        f"/worker/jobs/{job['id']}/complete",
                        json={"attempts": job["attempts"], "error": str(exc)[:1000]},
                    )
                    failed.raise_for_status()
            except Exception:
                log.exception("Worker polling failed")
                await asyncio.sleep(settings.worker_poll_seconds)


if __name__ == "__main__":
    asyncio.run(run())
