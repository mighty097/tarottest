from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_tracked_files_are_ignored() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is unavailable")

    result = subprocess.run(
        ["git", "ls-files", "-ci", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert not result.stdout.strip(), "Tracked files are excluded by .gitignore:\n" + result.stdout
