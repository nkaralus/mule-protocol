"""Tests for Tier 2 & 3 Forge Refinery: revision/fingerprint splitting, anti-reward-hacking, replay, rag_recipes_fts, and build_messages export."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db, rag2_write
from mule_protocol import export_bench, smelt


def test_revision_splitting_anti_reward_hacking_dedup_and_replay(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    sdir = tmp_path / "trajectories"
    sdir.mkdir()

    records = [
        # 1. Same (base_revision, scene_sha256, model_fingerprint) -> dpo_single
        json.dumps({
            "timestamp": "2026-12-13T10:00:01+00:00",
            "session_id": "sess-1",
            "ai_family": "antigravity",
            "repo_path": "demo_pack",
            "tool_name": "studio_build.paint_pbr",
            "full_args": {"op": "paint_pbr", "spec": {"normal": True, "heightmap": True, "preset": "dragon"}},
            "base_revision": 5,
            "scene_sha256": "abc123",
            "model_fingerprint": "dragon.geo.json",
            "error_code": "H_PARAM",
            "error_detail": "cannot wire both normal and heightmap in texture_set",
            "diff_summary": "",
            "outcome": "TRAP",
        }),
        json.dumps({
            "timestamp": "2026-12-13T10:00:05+00:00",
            "session_id": "sess-1",
            "ai_family": "antigravity",
            "repo_path": "demo_pack",
            "tool_name": "studio_build.paint_pbr",
            "full_args": {"op": "paint_pbr", "spec": {"normal": True, "preset": "dragon"}},
            "base_revision": 5,
            "scene_sha256": "abc123",
            "model_fingerprint": "dragon.geo.json",
            "error_code": None,
            "error_detail": "",
            "diff_summary": "updated texture_set.json",
            "outcome": "PASS",
        }),
        # 2. Different base_revision / scene_sha256 -> sft_multi
        json.dumps({
            "timestamp": "2026-12-13T10:01:00+00:00",
            "session_id": "sess-2",
            "ai_family": "claude_code",
            "repo_path": "demo_pack",
            "tool_name": "model_validate",
            "full_args": {"project": "demo_pack", "model_file": "src/models/ship.geo.json"},
            "base_revision": 1,
            "scene_sha256": "sha_old",
            "model_fingerprint": "ship.geo.json",
            "error_code": "VERIFY_FAILED",
            "error_detail": "floating part detected",
            "diff_summary": "",
            "outcome": "TRAP",
        }),
        json.dumps({
            "timestamp": "2026-12-13T10:01:10+00:00",
            "session_id": "sess-2",
            "ai_family": "claude_code",
            "repo_path": "demo_pack",
            "tool_name": "model_validate",
            "full_args": {"project": "demo_pack", "model_file": "src/models/ship.geo.json", "kind": "entity"},
            "base_revision": 2,
            "scene_sha256": "sha_new",
            "model_fingerprint": "ship.geo.json",
            "error_code": None,
            "error_detail": "",
            "diff_summary": "snapped child cube",
            "outcome": "PASS",
        }),
        # 3. Anti-reward-hacking: introduces # noqa -> rejected as slag
        json.dumps({
            "timestamp": "2026-12-13T10:02:00+00:00",
            "session_id": "sess-3",
            "ai_family": "local",
            "repo_path": "demo_pack",
            "tool_name": "cli:validate.py",
            "full_args": {"code": "assert x > 0"},
            "base_revision": 1,
            "scene_sha256": "sha1",
            "model_fingerprint": "",
            "error_code": "EXIT_1",
            "error_detail": "lint failed",
            "diff_summary": "",
            "outcome": "TRAP",
        }),
        json.dumps({
            "timestamp": "2026-12-13T10:02:05+00:00",
            "session_id": "sess-3",
            "ai_family": "local",
            "repo_path": "demo_pack",
            "tool_name": "cli:validate.py",
            "full_args": {"code": "assert x > 0  # noqa"},
            "base_revision": 1,
            "scene_sha256": "sha1",
            "model_fingerprint": "",
            "error_code": None,
            "error_detail": "",
            "diff_summary": "validate.py",
            "outcome": "PASS",
        }),
        # 4. Cosine > 0.92 duplicate of sess-1 -> increments frequency_count
        json.dumps({
            "timestamp": "2026-12-13T10:03:00+00:00",
            "session_id": "sess-4",
            "ai_family": "antigravity",
            "repo_path": "demo_pack",
            "tool_name": "studio_build.paint_pbr",
            "full_args": {"op": "paint_pbr", "spec": {"normal": True, "heightmap": True, "preset": "dragon"}},
            "base_revision": 9,
            "scene_sha256": "xyz999",
            "model_fingerprint": "dragon.geo.json",
            "error_code": "H_PARAM",
            "error_detail": "cannot wire both normal and heightmap in texture_set",
            "diff_summary": "",
            "outcome": "TRAP",
        }),
        json.dumps({
            "timestamp": "2026-12-13T10:03:05+00:00",
            "session_id": "sess-4",
            "ai_family": "antigravity",
            "repo_path": "demo_pack",
            "tool_name": "studio_build.paint_pbr",
            "full_args": {"op": "paint_pbr", "spec": {"normal": True, "preset": "dragon"}},
            "base_revision": 9,
            "scene_sha256": "xyz999",
            "model_fingerprint": "dragon.geo.json",
            "error_code": None,
            "error_detail": "",
            "diff_summary": "updated texture_set.json",
            "outcome": "PASS",
        }),
    ]
    (sdir / "scrapyard_2026-12-13.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")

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

    res = smelt.smelt_all(scrapyard_dir=sdir, usage_log_path=tmp_path / "missing.jsonl", db_path=db_path, replay=True)
    assert res["ok"] is True
    assert res["bloom_extracted"]["dpo_single"] == 1
    assert res["bloom_extracted"]["sft_multi"] == 1
    assert res["bloom_extracted"]["deduplicated"] == 1
    assert res["bloom_extracted"]["reward_hack_slag"] == 1
    assert res["replay"]["verified"] >= 2

    summary = smelt.refinery_summary(db_path=db_path)
    pbr_bloom = next(b for b in summary["pending_bloom"] if b["tool_name"] == "studio_build.paint_pbr")
    assert pbr_bloom["ingot_type"] == "dpo_single"
    assert pbr_bloom["frequency_count"] == 2
    assert pbr_bloom["replay_verified"] is True

    ship_bloom = next(b for b in summary["pending_bloom"] if b["tool_name"] == "model_validate")
    assert ship_bloom["ingot_type"] == "sft_multi"

    # Promote both to Pure Steel + rag_recipes_fts
    sop_file = tmp_path / "SOP.md"
    sop_file.write_text("# SOP\n\n## 5. NEGATIVE RULES\n- NEVER break rules.\n\n## 6. Next\n", encoding="utf-8")
    p1 = smelt.promote_bloom_to_pure_steel(pbr_bloom["id"], db_path=db_path, sop_path=sop_file, tests_dir=tmp_path / "tests")
    p2 = smelt.promote_bloom_to_pure_steel(ship_bloom["id"], db_path=db_path, sop_path=sop_file, tests_dir=tmp_path / "tests")
    assert p1["ok"] and p2["ok"]

    # Check rag_recipes_fts top 3 query
    q = smelt.query_refinery("paint_pbr", db_path=db_path, limit=3)
    assert len(q["recipes"]) >= 1
    assert len(q["pure_steel"]) <= 3

    # Export SFT & two-layer DPO datasets via mule.prompt.build_messages
    exp = export_bench.export_all(db_path=db_path, out_dir=tmp_path / "data", include_thought=True)
    assert exp["sft_count"] == 2
    assert exp["dpo_syntax_count"] == 1  # H_PARAM
    assert exp["dpo_gates_count"] >= 1   # VERIFY_FAILED
    sft_row = json.loads(Path(exp["sft_path"]).read_text(encoding="utf-8").splitlines()[0])
    assert "<thought>" in sft_row["gemma_messages"][-1]["content"]
    assert "<|im_start|>system" in sft_row["qwen_chatml"]


def test_promote_refuses_empty_chosen_patch(tmp_path: Path) -> None:
    import pytest

    db_path = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(db_path)
    try:
        smelt._dedup_or_insert_bloom(conn, {
            "id": "bloom-empty-chosen", "session_id": "s", "ai_family": "t", "repo_path": "",
            "tool_name": "model_validate", "error_code": "POSE_FUZZ_FAIL", "rejected_args_json": "{}",
            "error_detail": "x", "chosen_args_json": "{}", "working_json_or_code": "",
            "root_cause_rule": "- NEVER ship unposed rigs", "source": "t", "ingot_type": "dpo_single",
            "base_revision": 0, "scene_sha256": "", "model_fingerprint": "", "trajectory_steps_json": "[]",
        })
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(ValueError, match="CHOSEN patch is empty"):
        smelt.promote_bloom_to_pure_steel("bloom-empty-chosen", db_path=db_path)
    conn = ensure_rag2_db(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM pure_steel").fetchone()[0] == 0
    finally:
        conn.close()


def test_reject_bloom_marks_rejected_empty(tmp_path: Path) -> None:
    import pytest

    db_path = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(db_path)
    try:
        smelt._dedup_or_insert_bloom(conn, {
            "id": "bloom-rej", "session_id": "s", "ai_family": "t", "repo_path": "",
            "tool_name": "model_validate", "error_code": "SCALE_BOUND_FAIL", "rejected_args_json": "{}",
            "error_detail": "x", "chosen_args_json": "{}", "working_json_or_code": "",
            "root_cause_rule": "- NEVER x", "source": "t", "ingot_type": "dpo_single",
            "base_revision": 0, "scene_sha256": "", "model_fingerprint": "", "trajectory_steps_json": "[]",
        })
        conn.commit()
    finally:
        conn.close()
    assert smelt.reject_bloom("bloom-rej", db_path=db_path)["status"] == "rejected_empty"
    assert smelt.refinery_summary(db_path=db_path)["pending_bloom"] == []
    with pytest.raises(ValueError):
        smelt.reject_bloom("bloom-rej", db_path=db_path)
