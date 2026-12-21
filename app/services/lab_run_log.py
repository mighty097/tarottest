"""Private, local JSONL log for explicit laboratory model runs."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from app.core.config import get_settings


def append_lab_run(request_data: dict, result: dict) -> str:
    """Append one complete lab run; never used by normal customer requests."""
    configured_path = Path(get_settings().lab_run_log_path).expanduser()
    project_root = Path(__file__).resolve().parents[2]
    path = configured_path if configured_path.is_absolute() else project_root / configured_path
    path.parent.mkdir(parents=True, exist_ok=True)

    run_id = uuid4().hex
    record = {
        "run_id": run_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "request": request_data,
        "result": result,
    }
    line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, line)
    finally:
        os.close(fd)
    return run_id
