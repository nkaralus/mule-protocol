"""Tests for synthesize_patch_from_ticket, RAG 2 FTS5 sync, branch_report --emit-schema-patches, and Stage B Vision eval."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db, rag2_search, rag2_write, sync_refinery_to_rag2_fts
from mule_protocol import branch_report, eval_adapter, ticket


def test_synthesize_patch_from_ticket_all_4_spatial_codes() -> None:
    p1 = ticket.synthesize_patch_from_ticket({
        "fault": {"code": "AABB_INTERSECTION", "message": "overlap"},
        "locus": {"entity_or_bone": "wing", "measured": {"overlap": 0.25, "axis": "y"}},
    })
    assert p1 and p1["delta"] == [0.0, 0.3, 0.0]

    p2 = ticket.synthesize_patch_from_ticket({
        "fault": {"code": "COPLANAR_Z_FIGHT", "message": "coplanar"},
        "locus": {"entity_or_bone": "head", "measured": {"delta_px": 0.0002, "axis": "z"}},
    })
    assert p2 and p2["delta"][2] >= 0.002

    p3 = ticket.synthesize_patch_from_ticket({
        "fault": {"code": "VIEWPORT_BOUNDS_CLIP", "message": "uv overflow"},
        "locus": {"entity_or_bone": "body", "measured": {"uv": [80, 70], "size": [8, 8]}, "expected_bound": {"texture_width": 64, "texture_height": 64}},
    })
    assert p3 and p3["uv"] == [56, 56]

    p4 = ticket.synthesize_patch_from_ticket({
        "fault": {"code": "DETACHED_HIERARCHY", "message": "floating"},
        "locus": {"entity_or_bone": "arm", "expected_bound": {"parent_support": [1.0, 8.0, 2.0]}},
    })
    assert p4 and p4["origin"] == [1.0, 8.0, 2.0]


def test_rag2_fts5_sync_and_review_staging_resolution(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    rag2_write({
        "id": "staging-1",
        "domain": "review_staging",
        "title": "harness trap: model_validate -> H_PATH",
        "do_not_use": "bad path",
        "payload": {"code": "H_PATH", "status": "pending_review"},
    }, db_path=db_path)

    conn = ensure_rag2_db(db_path)
    conn.execute(
        """INSERT INTO pure_steel
           (id, bloom_id, tool_name, error_code, title, root_cause_rule, sop_rule, promoted_at, gate, fix_formula, golden_example_json)
           VALUES ('pure-hpath', 'b-1', 'model_validate', 'H_PATH', 'Pure H_PATH', 'use project rel path', '- NEVER', '2026-12-13', 'H_PATH', 'fix', '{}')"""
    )
    conn.commit()
    conn.close()

    for _ in range(3):
        branch_report.record_branch_event(
            tool_branch="visual_gate_check", model_tier="frontier", pass_at_1=0.0, error_code="HANDLER", db_path=db_path
        )

    sync_res = sync_refinery_to_rag2_fts(db_path=db_path)
    assert sync_res["synced_pure_steel"] == 1
    assert sync_res["synced_branch_clusters"] == 1
    assert sync_res["resolved_review_staging"] == 1

    hits = rag2_search("H_PATH", domain="distilled_patterns", db_path=db_path)
    assert any(h["id"] == "pure-hpath" for h in hits["results"])

    prop_res = branch_report.emit_schema_patches(db_path=db_path, out_path=tmp_path / "proposals.json")
    assert prop_res["count"] >= 1
    assert (tmp_path / "proposals.json").is_file()


def test_stage_b_vision_eval_and_smelt_ps1_stages() -> None:
    vis_rows = [
        {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": json.dumps({"verdict": "REJECT", "code": "AABB_INTERSECTION", "locus": {"entity_or_bone": "wing"}})}]}
        for _ in range(7)
    ]
    ev = eval_adapter.evaluate_vision_inspector(vis_rows)
    assert ev["defect_code_accuracy"] == 1.0
    assert ev["entity_or_bone_accuracy"] == 1.0

    ps1 = (Path(__file__).resolve().parent.parent / "scripts" / "smelt.ps1").read_text(encoding="utf-8")
    assert "qwen-forge-v1" in ps1
    assert "gemma4-inspector-v1" in ps1
    assert "FastVisionModel" in ps1
