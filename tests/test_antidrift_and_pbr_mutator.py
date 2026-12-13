"""Tests for Part A anti-drift guardrails and Part B.1 PBR/UV/Mirror counterfactual mutator."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule import constrain
from mule_protocol import branch_report, eval_adapter, mutate_spatial, ticket


def test_canary_bench_regression_rejects_promotion(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    holdout_path = tmp_path / "holdout.jsonl"
    canary_path = tmp_path / "canary.jsonl"
    holdout_path.write_text(json.dumps({"id": "h1", "layer": "L3_VISUAL", "error_code": "AABB_INTERSECTION", "chosen": "ok"}) + "\n", encoding="utf-8")
    canary_path.write_text(
        "\n".join(json.dumps({"id": f"c{i}", "expected": "ok"}) for i in range(10)) + "\n",
        encoding="utf-8",
    )

    # Candidate improves holdout (+100%) but drops canary by 20% (> 1.5%) -> REJECTED
    res = eval_adapter.run_eval(
        prod_adapter="prod",
        cand_adapter="cand",
        holdout_path=holdout_path,
        canary_path=canary_path,
        db_path=db_path,
        predict_fn=lambda adapter, row: (
            (False if row["id"].startswith("h") else True)
            if adapter == "prod"
            else (True if row["id"].startswith("h") else (int(row["id"][1:]) < 8))
        ),
    )
    assert res["approved"] is False
    assert res["canary_drop"] == 0.2


def test_gbnf_forced_token_rate_and_blind_vision_prompt(tmp_path: Path) -> None:
    rate = constrain.compute_gbnf_forced_token_rate(15, 100)
    assert rate == 0.15
    db_path = tmp_path / "rag2.sqlite"
    branch_report.record_branch_event(tool_branch="studio_build.compile_geo", gbnf_forced_token_rate=rate, db_path=db_path)
    conn = ensure_rag2_db(db_path)
    got = conn.execute("SELECT gbnf_forced_token_rate FROM branch_telemetry").fetchone()[0]
    conn.close()
    assert got == 0.15

    blind = eval_adapter.build_blind_vision_prompt("shot.png", {
        "stem": "dragon", "kind": "entity", "error_code": "SECRET_FAULT", "chosen_block": "BUILDER_HINT", "diff_summary": "diff"
    })
    assert blind["image"] == "shot.png"
    assert "error_code" not in blind["neutral_spec"]
    assert "chosen_block" not in blind["neutral_spec"]
    assert "diff_summary" not in blind["neutral_spec"]


def test_pbr_uv_mirror_mutator_and_synthesizer() -> None:
    model = {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.pbr_test", "texture_width": 64, "texture_height": 64},
            "bones": [
                {"name": "body", "pivot": [0, 8, 0], "cubes": [{"origin": [-4, 4, -2], "size": [8, 8, 4], "uv": [0, 0]}]},
                {"name": "left_arm", "parent": "body", "pivot": [0, 12, 0], "cubes": [{"origin": [4, 4, -2], "size": [4, 8, 4], "uv": [24, 0]}]},
            ],
        }],
    }
    pairs = mutate_spatial.generate_mutations_for_geo(model, target_file="pbr_test.geo.json")
    codes = {p["error_code"] for p in pairs}
    assert {"PBR_MISSING_COLOR", "MERS_CHANNEL_OUT_OF_RANGE", "UV_BLEED_OVERLAP", "MIRROR_INFLATE_TRAP"} <= codes

    for code in ("PBR_MISSING_COLOR", "MERS_CHANNEL_OUT_OF_RANGE", "UV_BLEED_OVERLAP", "MIRROR_INFLATE_TRAP"):
        patch = ticket.synthesize_patch_from_ticket({"fault": {"code": code}, "locus": {"entity_or_bone": "left_arm"}})
        assert patch is not None
        assert patch["code"] == code
