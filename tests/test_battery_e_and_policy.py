"""Tests for Battery E kinematic/Molang mutator + patchers, 4-quadrant branch_policy.py, and 1.5x organic weighting."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import branch_policy, branch_report, export_bench, mutate_spatial, ticket


def test_battery_e_mutator_and_synthesizer_all_4_codes() -> None:
    model = {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.rig_e", "texture_width": 64, "texture_height": 64},
            "bones": [
                {"name": "root", "pivot": [0, 8, 0], "cubes": [{"origin": [-4, 4, -2], "size": [8, 8, 4], "uv": [0, 0]}]},
                {"name": "arm", "parent": "root", "pivot": [0, 12, 0], "cubes": [{"origin": [4, 4, -2], "size": [4, 8, 4], "uv": [24, 0]}]},
            ],
        }],
    }
    pairs = mutate_spatial.generate_mutations_for_geo(model, target_file="rig_e.geo.json")
    codes = {p["error_code"] for p in pairs}
    assert {
        "HIERARCHY_CYCLE_OR_ORPHAN",
        "PIVOT_SOCKET_DETACH",
        "COMPOUND_KINEMATIC_CLIP",
        "MOLANG_QUERY_OR_LINK_BROKEN",
    } <= codes

    for code in ("HIERARCHY_CYCLE_OR_ORPHAN", "PIVOT_SOCKET_DETACH", "COMPOUND_KINEMATIC_CLIP", "MOLANG_QUERY_OR_LINK_BROKEN"):
        patch = ticket.synthesize_patch_from_ticket({"fault": {"code": code}, "locus": {"entity_or_bone": "arm"}})
        assert patch is not None
        assert patch["code"] == code


def test_branch_policy_4_quadrants_and_organic_weight(tmp_path: Path) -> None:
    assert branch_policy.classify_quadrant(0.90, 0.10)["mode"] == "local_locked"
    assert branch_policy.classify_quadrant(0.90, 0.25)["mode"] == "local_caged"
    assert branch_policy.classify_quadrant(0.50, 0.10)["mode"] == "rung2_escalate"
    q4 = branch_policy.classify_quadrant(0.50, 0.30)
    assert q4["mode"] == "missing_jig" and q4["alert"] == "MISSING_JIG_ALERT"

    db_path = tmp_path / "rag2.sqlite"
    for _ in range(10):  # local_locked needs >= 10 samples
        branch_report.record_branch_event(tool_branch="b_q1", pass_at_1=0.95, gbnf_forced_token_rate=0.05, db_path=db_path)
    for _ in range(9):  # 9 samples stays in probation
        branch_report.record_branch_event(tool_branch="b_young", pass_at_1=0.99, gbnf_forced_token_rate=0.01, db_path=db_path)
    for _ in range(10):  # local_caged also needs >= 10 samples
        branch_report.record_branch_event(tool_branch="b_q2", pass_at_1=0.90, gbnf_forced_token_rate=0.30, db_path=db_path)
    branch_report.record_branch_event(tool_branch="b_q3", pass_at_1=0.50, gbnf_forced_token_rate=0.05, db_path=db_path)
    branch_report.record_branch_event(tool_branch="b_q4", pass_at_1=0.40, gbnf_forced_token_rate=0.40, db_path=db_path)

    out_p = tmp_path / "branch_routing.json"
    pol = branch_policy.compile_branch_policy(db_path=db_path, out_paths=[out_p])
    assert pol["routing"]["b_q1"]["mode"] == "local_locked"
    assert pol["routing"]["b_young"]["mode"] == "probation"
    assert pol["routing"]["b_q2"]["mode"] == "local_caged"
    assert pol["routing"]["b_q3"]["mode"] == "rung2_escalate"
    assert pol["routing"]["b_q4"]["mode"] == "missing_jig"
    assert len(pol["alerts"]) == 1
    assert out_p.is_file()

    # Verify 1.5x organic priority weight & 2.0x local_caged weight
    w = export_bench.compute_curriculum_weight(
        "L3_VISUAL",
        source="production_addon_harvest",
        tool_branch="b_q2",
        caged_branches=set(pol["caged_branches"]),
    )
    assert w == round(4.0 * 1.5 * 2.0, 4)


def test_local_locked_requires_min_samples() -> None:
    assert branch_policy.classify_quadrant(0.90, 0.10, 9)["mode"] == "probation"
    assert branch_policy.classify_quadrant(0.90, 0.10, 10)["mode"] == "local_locked"
    assert branch_policy.classify_quadrant(0.84, 0.10, 50)["mode"] != "local_locked"
    assert branch_policy.classify_quadrant(0.90, 0.16, 50)["mode"] != "local_locked"
