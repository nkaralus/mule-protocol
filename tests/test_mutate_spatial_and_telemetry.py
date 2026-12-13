"""Tests for Bedrock counterfactual spatial mutator and adapter_eval_telemetry adaptive weighting."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import eval_adapter, mutate_spatial


def _golden_entity_geo() -> dict:
    return {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.demo_mob",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 1, 0],
            },
            "bones": [
                {
                    "name": "body",
                    "pivot": [0, 8, 0],
                    "cubes": [{"origin": [-4, 4, -2], "size": [8, 8, 4], "uv": [0, 0]}],
                },
                {
                    "name": "head",
                    "parent": "body",
                    "pivot": [0, 12, 0],
                    "cubes": [{"origin": [-4, 12, -4], "size": [8, 8, 8], "uv": [0, 16]}],
                },
            ],
        }],
    }


def test_bedrock_counterfactual_mutations_cover_all_4_codes() -> None:
    model = _golden_entity_geo()
    pairs = mutate_spatial.generate_mutations_for_geo(
        model,
        target_file="demo_mob.geo.json",
        spatial_multipliers={
            "AABB_INTERSECTION": 1.0,
            "COPLANAR_Z_FIGHT": 2.0,
            "VIEWPORT_BOUNDS_CLIP": 1.0,
            "DETACHED_HIERARCHY": 1.0,
        },
    )
    codes = {p["error_code"] for p in pairs}
    assert {"AABB_INTERSECTION", "COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "DETACHED_HIERARCHY"} <= codes
    assert all(p["source"] == "counterfactual_mutator" for p in pairs)
    z_pair = next(p for p in pairs if p["error_code"] == "COPLANAR_Z_FIGHT")
    assert z_pair["curriculum_weight"] == round(0.85 * 2.0, 4)


def test_adapter_eval_telemetry_persists_and_scales_multipliers(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    sft_path = tmp_path / "sft.jsonl"
    holdout_path = tmp_path / "holdout.jsonl"
    rows = [
        {"id": "1", "layer": "L3_VISUAL", "error_code": "AABB_INTERSECTION", "gate": "L3", "chosen": "ok"},
        {"id": "2", "layer": "L3_VISUAL", "error_code": "COPLANAR_Z_FIGHT", "gate": "L3", "chosen": "ok"},
    ]
    holdout_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Candidate misses COPLANAR_Z_FIGHT (miss_rate=1.0 -> multiplier 3.0) and hits AABB_INTERSECTION (miss_rate=0.0 -> 1.0)
    res = eval_adapter.run_eval(
        prod_adapter="prod",
        cand_adapter="cand",
        holdout_path=holdout_path,
        sft_path=sft_path,
        db_path=db_path,
        predict_fn=lambda adapter, row: row.get("error_code") == "AABB_INTERSECTION" if adapter == "cand" else False,
    )
    assert res["approved"] is True
    mults = eval_adapter.latest_spatial_multipliers(db_path=db_path)
    assert mults["AABB_INTERSECTION"] == 1.0
    assert mults["COPLANAR_Z_FIGHT"] == 3.0

    # Verify row was persisted in adapter_eval_telemetry
    conn = ensure_rag2_db(db_path)
    cnt = conn.execute("SELECT COUNT(*) FROM adapter_eval_telemetry").fetchone()[0]
    conn.close()
    assert cnt == 1
