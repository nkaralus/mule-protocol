"""Stage B promotion gate: a tie with base, a sub-floor score or a tiny holdout must never approve (promoted=True)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mule_protocol import eval_adapter as E


def _run(monkeypatch: pytest.MonkeyPatch, tuned_acc: float, base_acc: float, n: int) -> dict:
    calls = []

    def evaluator(rows, predict_fn=None, **kw):
        calls.append(1)
        return {"holdout_count": n, "defect_code_accuracy": tuned_acc if len(calls) == 1 else base_acc,
                "entity_or_bone_accuracy": 0.5}

    monkeypatch.setattr(E, "evaluate_vision_inspector", evaluator)
    runner = SimpleNamespace(predict=lambda r, adapter=True: {}, stats={True: {"n": 1, "ok": 1}, False: {"n": 1, "ok": 1}},
                             samples={True: [], False: []})
    return E.run_vision_eval([], runner)


def test_tie_with_base_is_not_promoted(monkeypatch):
    assert _run(monkeypatch, 0.6, 0.6, 20)["approved"] is False
    assert _run(monkeypatch, 0.2222, 0.2222, 18)["approved"] is False  # the 2026-12-17 overnight run


def test_below_floor_is_not_promoted(monkeypatch):
    assert _run(monkeypatch, 0.4, 0.1, 20)["approved"] is False  # +0.30 over base but under the 0.50 floor


def test_small_holdout_is_not_promoted(monkeypatch):
    assert _run(monkeypatch, 0.9, 0.2, 10)["approved"] is False


def test_genuine_improvement_above_margin_and_floor_is_promoted(monkeypatch):
    assert _run(monkeypatch, 0.7, 0.4, 18)["approved"] is True
    assert _run(monkeypatch, 0.55, 0.50, 15)["approved"] is True  # exactly at margin, floor and minimum size


def test_just_under_margin_is_not_promoted():
    assert E.vision_gate(0.60, 0.56, 20) is False
