from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_tracked_files_are_ignored() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is unavailable")

    repository = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if repository.returncode != 0 or repository.stdout.strip() != "true":
        pytest.skip("repository metadata is not included in this source-only audit package")

    result = subprocess.run(
        ["git", "ls-files", "-ci", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert not result.stdout.strip(), "Tracked files are excluded by .gitignore:\n" + result.stdout


def test_docker_context_excludes_private_and_lab_artifacts() -> None:
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()

    assert ".env.*" in dockerignore
    assert "!.env.example" in dockerignore
    assert "private/" in dockerignore
    assert "data/lab_runs*.jsonl" in dockerignore
