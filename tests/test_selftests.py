"""Run every component self-test under pytest.

Each component ships a standalone `selftest*.py` script that exits non-zero on
failure and needs no model server, GPU or database (Postgres checks are skipped
unless EMOMAS_TEST_PG_DSN is set). This module discovers those scripts, so a new
component's self-test is picked up without editing this file, and runs each one
in a fresh interpreter from the repository root, the same way the README shows.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SEARCH_ROOTS = ("emomas", "verifier")
TIMEOUT_S = 600


def _discover() -> list[Path]:
    found: list[Path] = []
    for root in SEARCH_ROOTS:
        found.extend(sorted((REPO_ROOT / root).rglob("selftest*.py")))
    return [p for p in found if "__pycache__" not in p.parts]


SELFTESTS = _discover()


@pytest.mark.parametrize(
    "script", SELFTESTS, ids=[p.relative_to(REPO_ROOT).as_posix() for p in SELFTESTS]
)
def test_selftest(script: Path) -> None:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT_S,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
        pytest.fail(f"{script.name} exited with {proc.returncode}:\n{tail}")


def test_character_library_is_valid() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/characters.py", "validate"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
