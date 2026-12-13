"""Tests for unified spatial fault taxonomy, curriculum weighting, and eval_adapter promotion gate."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import eval_adapter, export_bench, ticket


def test_unified_spatial_fault_codes() -> None:
    assert ticket.map_spatial_fault_code("SOLID_OVERLAP", "") == "AABB_INTERSECTION"
    assert ticket.map_spatial_fault_code("Z_FIGHTING", "coplanar < 0.001") == "COPLANAR_Z_FIGHT"
    assert ticket.map_spatial_fault_code("SCALE_BOUND_FAIL", "UV out of bounds") == "VIEWPORT_BOUNDS_CLIP"
    assert ticket.map_spatial_fault_code("UNCOMMITTED_EXPORT", "floating part") == "DETACHED_HIERARCHY"


def test_curriculum_weights_l1_cap_and_dpo_betas(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(db_path)

    # Seed 10 L1_SYNTAX + 2 L3_VISUAL pure_steel rows
    for i in range(10):
        conn.execute(
            """INSERT INTO bloom_steel
               (id, tool_name, error_code, root_cause_rule, created_at, ai_family, builder_ai_family, inspector_ai_family)
               VALUES (?, 'mule', 'MULE', 'fix slot', '2026-12-13', 'antigravity', 'antigravity', 'antigravity')""",
            (f"b-l1-{i}",),
        )
        conn.execute(
            """INSERT INTO pure_steel
               (id, bloom_id, tool_name, error_code, title, root_cause_rule,
                rejected_args_json, chosen_args_json, working_json_or_code, sop_rule, promoted_at, gate, fix_formula)
               VALUES (?, ?, 'mule', 'MULE', 't', 'fix slot', '{}', '{"ok":1}', '', '- NEVER', '2026-12-13', 'MULE', 'fix')""",
            (f"p-l1-{i}", f"b-l1-{i}"),
        )
    for i in range(2):
        conn.execute(
            """INSERT INTO bloom_steel
               (id, tool_name, error_code, root_cause_rule, created_at, ai_family, builder_ai_family, inspector_ai_family)
               VALUES (?, 'model_validate', 'AABB_INTERSECTION', 'snap', '2026-12-13', 'issue_hunter', 'antigravity', 'claude_code')""",
            (f"b-l3-{i}",),
        )
        conn.execute(
            """INSERT INTO pure_steel
               (id, bloom_id, tool_name, error_code, title, root_cause_rule,
                rejected_args_json, chosen_args_json, working_json_or_code, sop_rule, promoted_at, gate, fix_formula)
               VALUES (?, ?, 'model_validate', 'AABB_INTERSECTION', 't', 'snap', '{}', '{"ok":1}', '', '- NEVER', '2026-12-13', 'L3_VISUAL', 'fix')""",
            (f"p-l3-{i}", f"b-l3-{i}"),
        )
    conn.commit()
    conn.close()

    res = export_bench.export_all(db_path=db_path, out_dir=tmp_path / "data")
    sft_rows = [json.loads(l) for l in Path(res["sft_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    l1_rows = [r for r in sft_rows if r["layer"] == "L1_SYNTAX"]
    l3_rows = [r for r in sft_rows if r["layer"] == "L3_VISUAL"]
    assert len(l1_rows) < len(sft_rows)  # L1_SYNTAX capped
    assert l3_rows[0]["curriculum_weight"] == round(4.0 * 1.5 * 1.25, 4)

    cfg = json.loads(Path(res["dpo_config_path"]).read_text(encoding="utf-8"))
    assert cfg["syntax_dpo"]["beta"] == 0.1
    assert cfg["gates_dpo"]["beta"] == 0.2


def test_eval_adapter_promotion_gate() -> None:
    # 1. Rejects < +2.0% overall improvement
    v1 = eval_adapter.evaluate_gate(
        {"overall": 0.80, "L1_SYNTAX": 0.90, "L3_VISUAL": 0.70},
        {"overall": 0.81, "L1_SYNTAX": 0.90, "L3_VISUAL": 0.72},
    )
    assert v1["approved"] is False

    # 2. Rejects > 1.0% regression on any individual layer even if overall >= +2.0%
    v2 = eval_adapter.evaluate_gate(
        {"overall": 0.80, "L1_SYNTAX": 0.90, "L3_VISUAL": 0.70},
        {"overall": 0.85, "L1_SYNTAX": 0.85, "L3_VISUAL": 0.85},
    )
    assert v2["approved"] is False
    assert v2["regressions"][0]["layer"] == "L1_SYNTAX"

    # 3. Approves when overall >= +2.0% and no layer drops > 1.0%
    v3 = eval_adapter.evaluate_gate(
        {"overall": 0.80, "L1_SYNTAX": 0.90, "L3_VISUAL": 0.70},
        {"overall": 0.84, "L1_SYNTAX": 0.895, "L3_VISUAL": 0.785},
    )
    assert v3["approved"] is True
