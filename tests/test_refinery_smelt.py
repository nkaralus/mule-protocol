"""Tests for Tier 2 & 3 Forge Refinery: Scrapyard -> Slag Cleaner -> Bloom Steel -> Pure Steel -> SFT/DPO."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db, rag2_write
from mule_protocol import smelt


def test_slag_cleaning_and_recovery_pair_welding(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    sdir = tmp_path / "trajectories"
    sdir.mkdir()

    # Write a scrapyard file with:
    # 1. Duplicate TRAP retry -> second becomes slag
    # 2. Recovery PASS -> welded with first TRAP into bloom_steel
    # 3. Dead-end syntax error with no PASS -> slag
    # 4. Malformed JSON line -> slag
    records = [
        json.dumps({
            "timestamp": "2026-12-13T10:00:01+00:00",
            "session_id": "sess-1",
            "ai_family": "antigravity",
            "repo_path": "demo_pack",
            "tool_name": "studio_build.paint_pbr",
            "full_args": {"op": "paint_pbr", "spec": {"normal": True, "heightmap": True}},
            "error_code": "H_PARAM",
            "error_detail": "cannot wire both normal and heightmap",
            "diff_summary": "",
            "outcome": "TRAP",
        }),
        json.dumps({
            "timestamp": "2026-12-13T10:00:02+00:00",
            "session_id": "sess-1",
            "ai_family": "antigravity",
            "repo_path": "demo_pack",
            "tool_name": "studio_build.paint_pbr",
            "full_args": {"op": "paint_pbr", "spec": {"normal": True, "heightmap": True}},
            "error_code": "H_PARAM",
            "error_detail": "cannot wire both normal and heightmap",
            "diff_summary": "",
            "outcome": "TRAP",
        }),
        json.dumps({
            "timestamp": "2026-12-13T10:00:05+00:00",
            "session_id": "sess-1",
            "ai_family": "antigravity",
            "repo_path": "demo_pack",
            "tool_name": "studio_build.paint_pbr",
            "full_args": {"op": "paint_pbr", "spec": {"normal": True}},
            "error_code": "",
            "error_detail": "",
            "diff_summary": "updated texture_set.json",
            "outcome": "PASS",
        }),
        json.dumps({
            "timestamp": "2026-12-13T10:01:00+00:00",
            "session_id": "sess-2",
            "ai_family": "claude_code",
            "repo_path": "demo_pack",
            "tool_name": "cli:gen_content.py",
            "full_args": {"command": ["python", "gen_content.py"]},
            "error_code": "EXIT_1",
            "error_detail": "SyntaxError: invalid syntax at line 12",
            "diff_summary": "",
            "outcome": "TRAP",
        }),
        "{broken json line",
    ]
    (sdir / "scrapyard_2026-12-13.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")

    # Seed a review_staging card for backfill
    rag2_write(
        {
            "id": "staging-trap-1",
            "domain": "review_staging",
            "title": "harness trap: model_validate -> H_PATH",
            "when_to_use": "When model_validate fails with H_PATH",
            "do_not_use": "Do not pass relative .. paths",
            "payload": {"code": "H_PATH", "status": "pending_review"},
        },
        db_path=db_path,
    )

    res = smelt.smelt_all(scrapyard_dir=sdir, usage_log_path=tmp_path / "missing_usage.jsonl", db_path=db_path)
    assert res["ok"] is True
    assert res["slag"]["duplicate_retry"] == 1
    assert res["slag"]["dead_end_syntax_error"] == 1
    assert res["bloom_extracted"] == 1
    assert res["backfilled"]["review_staging"] == 1

    summary = smelt.refinery_summary(db_path=db_path)
    assert summary["counts"]["scrapyard_slag"] == 3  # dup + dead-end syntax + malformed json
    assert summary["counts"]["bloom_pending"] == 2

    # Promote the scrapyard bloom ingot to Pure Steel
    scrap_bloom = next(b for b in summary["pending_bloom"] if b["source"] == "scrapyard")
    sop_file = tmp_path / "SOP.md"
    sop_file.write_text("# SOP\n\n## 5. NEGATIVE RULES\n- NEVER break rules.\n\n## 6. Next\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"

    promoted = smelt.promote_bloom_to_pure_steel(
        scrap_bloom["id"],
        db_path=db_path,
        sop_path=sop_file,
        tests_dir=tests_dir,
    )
    assert promoted["ok"] is True
    assert promoted["sop_updated"] is True
    assert Path(promoted["validator_stub_path"]).is_file()
    assert "NEVER" in sop_file.read_text(encoding="utf-8")

    # Query refinery finds pure_steel first
    q = smelt.query_refinery("paint_pbr", db_path=db_path)
    assert len(q["pure_steel"]) == 1
    assert q["pure_steel"][0]["id"] == promoted["pure_id"]

    # Export SFT and DPO JSONL datasets
    exp = smelt.export_datasets(db_path=db_path, out_dir=tmp_path / "data")
    assert exp["sft_count"] == 1
    assert exp["dpo_count"] == 1
    sft_row = json.loads(Path(exp["sft_path"]).read_text(encoding="utf-8").splitlines()[0])
    dpo_row = json.loads(Path(exp["dpo_path"]).read_text(encoding="utf-8").splitlines()[0])
    assert sft_row["tool_name"] == "studio_build.paint_pbr"
    assert dpo_row["chosen"]
    assert dpo_row["rejected"]
