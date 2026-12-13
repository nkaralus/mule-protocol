"""Keep bridge tests away from the real DLQ, mode file and node URLs."""
import sys
from pathlib import Path

import pytest

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _isolate_bridge_state(tmp_path, monkeypatch):
    monkeypatch.setenv("MULE_DLQ", str(tmp_path / "dlq.jsonl"))
    monkeypatch.setenv("MULE_MODE_FILE", str(tmp_path / "mode.json"))   # absent unless a test writes it
    monkeypatch.delenv("MULE_URL", raising=False)
    monkeypatch.delenv("MULE_EYES_URL", raising=False)
