"""Tests for branch_telemetry, Pillar 1 dynamic GBNF clamps, Pillar 2 2x2 SoM vision export, and Pillar 3 GRPO script."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule import constrain
from mule_protocol import branch_report, export_bench, mutate_spatial


def test_branch_telemetry_scorecard_and_tightening(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    branch_report.record_branch_event(tool_branch="model_validate", model_tier="frontier", pass_at_1=1.0, db_path=db_path)
    for _ in range(3):
        branch_report.record_branch_event(
            tool_branch="studio_build.compile_geo",
            model_tier="9B",
            rung=1,
            pass_at_1=0.0,
            error_code="H_PARAM",
            db_path=db_path,
        )

    sc = branch_report.branch_scorecard(db_path=db_path)
    assert sc["ok"] is True
    assert sc["branches"][0]["tool_branch"] == "model_validate"
    assert sc["branches"][0]["overall_pass_at_1"] == 1.0
    assert sc["tightening_candidates"][0]["tool_branch"] == "studio_build.compile_geo"
    assert sc["tightening_candidates"][0]["error_code"] == "H_PARAM"
    assert sc["tightening_candidates"][0]["failures"] == 3


def test_pillar1_dynamic_gbnf_and_json_schema_clamps() -> None:
    tkt = {
        "schema": "mule.shop_ticket/v1",
        "locus": {
            "entity_or_bone": "%Head",
            "expected_bound": {
                "enums": {"op": ["patch_rig"]},
                "ranges": {"coord_x": [0, 30]},
            },
        },
        "schema_clamps": {
            "slots": {"coord_x": {"type": "integer", "minimum": 0, "maximum": 30}},
        },
    }
    schema = constrain.to_json_schema(ticket_context=tkt)
    assert schema["properties"]["op"]["enum"] == ["patch_rig"]
    assert schema["properties"]["target"]["enum"] == ["%Head"]
    assert schema["properties"]["coord_x"]["minimum"] == 0
    assert schema["properties"]["coord_x"]["maximum"] == 30

    gbnf = constrain.to_gbnf(ticket_context=tkt)
    assert '"patch_rig"' in gbnf
    assert '"%Head"' in gbnf
    assert "coord-x ::= [0-9]{1,2}" in gbnf


def test_pillar2_som_render_and_vision_sft_export(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    ensure_rag2_db(db_path).close()
    model = {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.som_test", "texture_width": 64, "texture_height": 64},
            "bones": [
                {"name": "body", "pivot": [0, 8, 0], "cubes": [{"origin": [-4, 4, -2], "size": [8, 8, 4], "uv": [0, 0]}]},
                {"name": "head", "parent": "body", "pivot": [0, 12, 0], "cubes": [{"origin": [-4, 12, -4], "size": [8, 8, 8], "uv": [0, 16]}]},
            ],
        }],
    }
    pairs = mutate_spatial.generate_mutations_for_geo(
        model, target_file="som_test.geo.json", render_som=True, som_dir=tmp_path / "som"
    )
    assert pairs
    assert Path(pairs[0]["clean_som_image"]).is_file()
    assert Path(pairs[0]["mutated_som_image"]).is_file()

    out_dir = tmp_path / "data"
    out_dir.mkdir()
    (out_dir / "pure_steel_dpo_gates.jsonl").write_text(
        "\n".join(json.dumps(p) for p in pairs[:2]) + "\n", encoding="utf-8"
    )
    exp = export_bench.export_all(db_path=db_path, out_dir=out_dir)
    assert exp["vision_sft_count"] >= 3  # 2 REJECT + 1 APPROVE
    vis_rows = [json.loads(l) for l in Path(exp["vision_sft_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert any(json.loads(r["messages"][-1]["content"])["verdict"] == "REJECT" for r in vis_rows)
    assert any(json.loads(r["messages"][-1]["content"])["verdict"] == "APPROVE" for r in vis_rows)


def test_pillar3_smelt_ps1_has_enable_grpo() -> None:
    ps1 = Path(__file__).resolve().parent.parent / "scripts" / "smelt.ps1"
    txt = ps1.read_text(encoding="utf-8")
    assert "[switch]$EnableGrpo" in txt
    assert "GRPOTrainer" in txt
    assert "num_generations=4" in txt
