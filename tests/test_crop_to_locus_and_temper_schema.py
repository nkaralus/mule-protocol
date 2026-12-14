from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol.mutate_spatial import generate_mutations_for_geo
from mule_protocol.temper_schema import temper_schema_and_weights


def test_crop_to_locus_renders_zoom_panel(tmp_path: Path) -> None:
    geo = {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {"identifier": "geometry.zoom_mob", "texture_width": 64, "texture_height": 64},
            "bones": [
                {"name": "body", "pivot": [0, 8, 0], "cubes": [{"origin": [-4, 4, -2], "size": [8, 8, 4], "uv": [0, 0]}]},
                {"name": "head", "parent": "body", "pivot": [0, 12, 0], "cubes": [{"origin": [-3, 12, -3], "size": [6, 6, 6], "uv": [0, 16]}]},
            ],
        }],
    }
    muts = generate_mutations_for_geo(geo, render_som=True, som_dir=tmp_path, crop_to_locus=True)
    assert len(muts) >= 1
    zoom_items = [m for m in muts if m.get("mutated_zoom_image")]
    assert len(zoom_items) >= 1
    zpath = Path(zoom_items[0]["mutated_zoom_image"])
    assert zpath.is_file()


def test_temper_schema_reads_miss_rate_and_guards_overclamping(tmp_path: Path) -> None:
    dbp = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(dbp)
    conn.execute(
        """INSERT INTO adapter_eval_telemetry
           (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod, approved,
            aabb_intersection_miss_rate, coplanar_z_fight_miss_rate,
            viewport_bounds_clip_miss_rate, detached_hierarchy_miss_rate)
           VALUES ('2026-12-13T00:00:00Z', 'prod', 'cand', 0.85, 0.05, 1, 0.5, 0.25, 0.0, 0.0)"""
    )
    conn.commit()
    conn.close()

    props = tmp_path / "proposals.json"
    props.write_text(json.dumps({"proposals": []}), encoding="utf-8")
    res = temper_schema_and_weights(db_path=dbp, proposals_path=props, out_clamps_path=tmp_path / "clamps.json")
    assert res["ok"] is True
    assert res["round2_multipliers"]["AABB_INTERSECTION"] == 2.0
    assert res["round2_multipliers"]["COPLANAR_Z_FIGHT"] == 1.5
