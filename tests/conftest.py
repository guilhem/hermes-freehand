"""Shared test bootstrap.

Puts the repository root on ``sys.path`` so tests can ``from freehand import <module>``,
and gives every test its own HOME and HERMES_HOME so nothing touches a real profile.
Hermes core (``agent``, ``hermes_cli``, ``tools``, ``plugins``) is made importable by
``scripts/test.sh``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "os-home"
    hermes_home = home / ".hermes"
    hermes_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    for name in ("FREEHAND_FORCE", "FREEHAND_DISABLE"):
        monkeypatch.delenv(name, raising=False)
    return hermes_home
