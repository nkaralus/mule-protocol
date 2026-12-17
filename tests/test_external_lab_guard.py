"""External lab models must never feed local_qwen routing: real model name recorded, external_lab tier ignored by the policy."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import gauntlet_bench as G
from mule_protocol.branch_policy import compile_branch_policy
from mule_protocol.branch_report import EXTERNAL_LAB_TIER, is_production_model, record_branch_event


def _gen_pass(system: str, user: str):
    return "", [], 1.0


def test_is_production_model_names() -> None:
    assert is_production_model("qwen-forge-v1") and is_production_model("qwen-forge-v1-Q4_K_M") and is_production_model("")
    assert not is_production_model("LFM2-8B-A1B-forge-v1-mixed-IQ3_M") and not is_production_model("OLMoE-1B-7B-0125-Instruct-Q4_K_M")
    assert is_production_model("gemma4-inspector-v1-Q8_0", "vision") and not is_production_model("qwen-forge-v1", "vision")


def _rows(db: Path):
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT ai_family, model_tier, model_name FROM branch_telemetry WHERE model_tier != 'frontier_reference'").fetchall()
    finally:
        conn.close()


def test_gauntlet_records_served_model_and_tiers_external_models(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(G, "frontier_baselines", lambda roots: {})
    prod, lab = tmp_path / "prod.sqlite", tmp_path / "lab.sqlite"
    G.run_gauntlet(_gen_pass, branches=("mesh_mirror",), per_branch=2, db_path=prod, model_tag="qwen-forge-v1-Q4_K_M")
    G.run_gauntlet(_gen_pass, branches=("mesh_mirror",), per_branch=2, db_path=lab, model_tag="LFM2-8B-A1B-forge-v2-mixed-IQ3_M")
    assert {r[1:] for r in _rows(prod)} == {("q1_adapter", "qwen-forge-v1-Q4_K_M")}
    assert {r[1:] for r in _rows(lab)} == {(EXTERNAL_LAB_TIER, "LFM2-8B-A1B-forge-v2-mixed-IQ3_M")}


def test_no_telemetry_flag_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(G, "frontier_baselines", lambda roots: {})
    db = tmp_path / "none.sqlite"
    G.run_gauntlet(_gen_pass, branches=("mesh_mirror",), per_branch=2, db_path=db, log=False, model_tag="whatever")
    assert not db.exists() or _rows(db) == []
    assert "--no-telemetry" in Path(G.__file__).read_text(encoding="utf-8")


def test_policy_ignores_external_lab_rows(tmp_path: Path) -> None:
    db = tmp_path / "p.sqlite"
    ensure_rag2_db(db).close()
    for i in range(12):   # production: perfect
        record_branch_event(tool_branch="studio_build.mesh_mirror", ai_family="local_qwen", model_tier="q1_adapter", rung=1, pass_at_1=1.0,
                            db_path=db, model_name="qwen-forge-v1", session_id="prod")
    for i in range(12):   # newer lab model: all failures, would crush the window if counted
        record_branch_event(tool_branch="studio_build.mesh_mirror", ai_family="local_qwen", model_tier=EXTERNAL_LAB_TIER, rung=1, pass_at_1=0.0,
                            error_code="CONTRACT", db_path=db, model_name="LFM2-8B-A1B-forge-v1-mixed-IQ3_M", session_id="lab")
    out = tmp_path / "routing.json"
    compile_branch_policy(db_path=db, out_paths=[out], window=12)
    r = json.loads(out.read_text(encoding="utf-8"))["routing"]["studio_build.mesh_mirror"]
    assert r["pass_at_1"] == 1.0 and r["calls"] == 12 and r["mode"] == "local_locked"
