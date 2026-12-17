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


def test_retagged_lfm2_rows_are_excluded_from_policy_and_dry_run_writes_nothing(tmp_path: Path) -> None:
    db = tmp_path / "r.sqlite"
    ensure_rag2_db(db).close()
    conn = sqlite3.connect(db)
    for i in range(12):
        conn.execute("INSERT INTO branch_telemetry (timestamp,session_id,tool_branch,ai_family,model_tier,pass_at_1,model_name) VALUES (?,?,?,?,?,?,?)",
                     (f"2026-12-17T12:{i:02d}:00", "gauntlet-prod", "studio_build.compile_geo", "local_qwen", "q1_adapter", 1.0, "qwen-forge-v1"))
        # the post-retag shape: ai_family AND tier rewritten, plus a legacy bleed row that only the family marks
        conn.execute("INSERT INTO branch_telemetry (timestamp,session_id,tool_branch,ai_family,model_tier,pass_at_1,model_name) VALUES (?,?,?,?,?,?,?)",
                     (f"2026-12-17T20:{i:02d}:00", "gauntlet-lab", "studio_build.compile_geo", "external_lab", "external_lab", 0.0, "LFM2-8B-A1B-forge-v2-mixed-IQ3_M"))
        conn.execute("INSERT INTO branch_telemetry (timestamp,session_id,tool_branch,ai_family,model_tier,pass_at_1,model_name) VALUES (?,?,?,?,?,?,?)",
                     (f"2026-12-17T21:{i:02d}:00", "gauntlet-lab2", "studio_build.compile_geo", "external_lab", "q1_adapter", 0.0, ""))
    conn.commit()
    conn.close()
    out = tmp_path / "routing.json"
    res = compile_branch_policy(db_path=db, out_paths=[out], window=12)
    assert json.loads(out.read_text(encoding="utf-8"))["routing"]["studio_build.compile_geo"]["mode"] == "local_locked"
    assert res["ok"]


def test_record_branch_event_never_lets_a_named_lab_model_into_a_routing_tier(tmp_path: Path) -> None:
    db = tmp_path / "g.sqlite"
    record_branch_event(tool_branch="studio_build.x", ai_family="local_qwen", model_tier="q1_adapter", pass_at_1=0.0, db_path=db,
                        model_name="OLMoE-1B-7B-0125-Instruct-Q4_K_M", gguf="OLMoE.gguf", fault_detail="CONTRACT: missing key\n  'axis' " + "x" * 400)
    conn = sqlite3.connect(db)
    fam, tier, name, gguf, detail = conn.execute("SELECT ai_family, model_tier, model_name, gguf, fault_detail FROM branch_telemetry").fetchone()
    conn.close()
    assert (fam, tier, name, gguf) == (EXTERNAL_LAB_TIER, EXTERNAL_LAB_TIER, "OLMoE-1B-7B-0125-Instruct-Q4_K_M", "OLMoE.gguf")
    assert "\n" not in detail and len(detail) <= 160 and detail.startswith("CONTRACT: missing key 'axis'")


def test_gauntlet_persists_gguf_and_one_line_fault_detail_and_additive_migration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(G, "frontier_baselines", lambda roots: {})
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)     # a legacy store without the new columns must be upgraded in place, rows kept
    ensure_rag2_db(db).close()
    conn.close()
    conn = sqlite3.connect(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(branch_telemetry)")}
    conn.close()
    assert {"model_name", "gguf", "fault_detail"} <= cols
    G.run_gauntlet(lambda s, u: ("not json", [], 1.0), branches=("mesh_mirror",), per_branch=1, db_path=db, model_tag="qwen-forge-v1-Q4_K_M", gguf="qwen-forge-v1-Q4_K_M.gguf")
    conn = sqlite3.connect(db)
    name, gguf, detail, err = conn.execute("SELECT model_name, gguf, fault_detail, error_code FROM branch_telemetry WHERE model_tier != 'frontier_reference'").fetchone()
    conn.close()
    assert name == "qwen-forge-v1-Q4_K_M" and gguf == "qwen-forge-v1-Q4_K_M.gguf" and err and detail and "\n" not in detail and len(detail) <= 160
