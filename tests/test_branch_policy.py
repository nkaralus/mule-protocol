"""Branch policy: local_locked needs pass_at_1 >= 0.85, forced rate <= 0.15 AND >= 10 samples."""
from __future__ import annotations

from pathlib import Path

from mule_protocol import branch_policy, branch_report


def test_local_locked_requires_min_samples() -> None:
    assert branch_policy.classify_quadrant(0.90, 0.10, 9)["mode"] == "probation"
    assert branch_policy.classify_quadrant(0.90, 0.10, 10)["mode"] == "local_locked"
    assert branch_policy.classify_quadrant(0.85, 0.15, 10)["mode"] == "local_locked"
    assert branch_policy.classify_quadrant(0.84, 0.10, 50)["mode"] != "local_locked"
    assert branch_policy.classify_quadrant(0.90, 0.16, 50)["mode"] != "local_locked"


def test_compile_policy_keeps_young_branch_in_probation(tmp_path: Path) -> None:
    db = tmp_path / "rag2.sqlite"
    for _ in range(9):
        branch_report.record_branch_event(tool_branch="young", pass_at_1=0.99, gbnf_forced_token_rate=0.01, db_path=db)
    for _ in range(10):
        branch_report.record_branch_event(tool_branch="mature", pass_at_1=0.99, gbnf_forced_token_rate=0.01, db_path=db)
    pol = branch_policy.compile_branch_policy(db_path=db, out_paths=[tmp_path / "r.json"])
    assert pol["routing"]["young"]["mode"] == "probation"
    assert pol["routing"]["mature"]["mode"] == "local_locked"
