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


def _seed(db: Path, rows) -> None:
    from bridge.rag2_store import ensure_rag2_db
    conn = ensure_rag2_db(db)
    for i, (p1, ts) in enumerate(rows):
        conn.execute("INSERT INTO branch_telemetry (timestamp, tool_branch, model_tier, pass_at_1, gbnf_forced_token_rate)"
                     " VALUES (?, 'b', 'q1_adapter', ?, 0.0)", (ts, p1))
    conn.commit()
    conn.close()


def _rows():
    old = [(0.0, f"2026-12-16T10:00:{i:02d}+00:00") for i in range(10)]    # pre-fix contract: all fail
    new = [(1.0, f"2026-12-16T12:00:{i:02d}+00:00") for i in range(12)]    # post-fix: all pass
    return old + new


def test_rolling_window_ignores_prefix_rows_and_promotes(tmp_path: Path) -> None:
    db = tmp_path / "r.sqlite"
    _seed(db, _rows())
    out = [tmp_path / "o.json"]
    allrows = branch_policy.compile_branch_policy(db_path=db, out_paths=out, window=0)["routing"]["b"]
    assert allrows["calls"] == 22 and allrows["mode"] != "local_locked"            # 12/22 drags it down
    win = branch_policy.compile_branch_policy(db_path=db, out_paths=out, window=12)["routing"]["b"]
    assert win["calls"] == 12 and win["pass_at_1"] == 1.0 and win["mode"] == "local_locked"
    dflt = branch_policy.compile_branch_policy(db_path=db, out_paths=out)           # default window = 20: 12 new + 8 old
    assert dflt["window"] == 20 and dflt["routing"]["b"]["calls"] == 20


def test_since_ts_cutoff_and_validation(tmp_path: Path) -> None:
    import pytest
    db = tmp_path / "r.sqlite"
    _seed(db, _rows())
    pol = branch_policy.compile_branch_policy(db_path=db, out_paths=[tmp_path / "o.json"], since_ts="2026-12-16T11:00:00Z")
    r = pol["routing"]["b"]
    assert r["calls"] == 12 and r["mode"] == "local_locked" and pol["since_ts"].startswith("2026-12-16T11:00:00")
    with pytest.raises(ValueError):
        branch_policy.compile_branch_policy(db_path=db, out_paths=[tmp_path / "o.json"], since_ts="not-a-date")
    with pytest.raises(ValueError):
        branch_policy.compile_branch_policy(db_path=db, out_paths=[tmp_path / "o.json"], window=-1)
