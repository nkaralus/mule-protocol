"""Tests for apply_proposals.py anti-over-clamping gate (REJECTED_OVERCONSTRAINED)."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import apply_proposals


def test_apply_proposals_widens_ranges_and_quarantines_overconstrained_patterns(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(db_path)
    # Historical PURE_STEEL asset with passes=6 (exceeds [1, 4]) and version="1.2.3-rc1" (fails strict regex)
    conn.execute(
        """INSERT INTO pure_steel
           (id, bloom_id, tool_name, error_code, title, root_cause_rule,
            rejected_args_json, chosen_args_json, working_json_or_code, sop_rule, promoted_at, gate, fix_formula)
           VALUES ('p-hist-1', 'b-1', 'studio_build.refine_detail_passes', 'HANDLER', 't', 'r',
                   '{}', '{"passes": 6, "op": "refine_detail_passes"}', '', '- NEVER', '2026-12-13', 'HANDLER', 'f')"""
    )
    conn.execute(
        """INSERT INTO pure_steel
           (id, bloom_id, tool_name, error_code, title, root_cause_rule,
            rejected_args_json, chosen_args_json, working_json_or_code, sop_rule, promoted_at, gate, fix_formula)
           VALUES ('p-hist-2', 'b-2', 'package_pack', 'H_GATE', 't', 'r',
                   '{}', '{"version": "1.2.3-rc1"}', '', '- NEVER', '2026-12-13', 'H_GATE', 'f')"""
    )
    conn.commit()
    conn.close()

    prop_path = tmp_path / "proposals.json"
    prop_path.write_text(json.dumps({
        "proposals": [
            {
                "tool_branch": "studio_build.refine_detail_passes",
                "error_code": "HANDLER",
                "rule_text": "bounded passes",
                "fix_formula": "use [1, 4]",
                "validator_slot_rules": {},
                "compile_clamps_default": {"enums": {"op": ["refine_detail_passes"]}, "ranges": {"passes": [1, 4]}},
            },
            {
                "tool_branch": "package_pack",
                "error_code": "H_GATE",
                "rule_text": "strict semver",
                "fix_formula": "bump version",
                "validator_slot_rules": {"version": {"type": "string", "pattern": r"[0-9]+\.[0-9]+\.[0-9]+"}},
                "compile_clamps_default": {},
            },
        ]
    }), encoding="utf-8")

    out_clamps = tmp_path / "active_clamps.json"
    res = apply_proposals.apply_proposals(proposals_path=prop_path, db_path=db_path, out_clamps_path=out_clamps)
    assert res["applied"] == 1
    assert res["widened"] == 1
    assert res["quarantined"] == 1
    assert res["quarantined_items"][0]["tool_branch"] == "package_pack"
    assert "REJECTED_OVERCONSTRAINED" in res["quarantined_items"][0]["quarantine_reason"]

    active = json.loads(out_clamps.read_text(encoding="utf-8"))["active"]
    widened_range = active["studio_build.refine_detail_passes:HANDLER"]["compile_clamps_default"]["ranges"]["passes"]
    assert widened_range == [1, 6.0]
