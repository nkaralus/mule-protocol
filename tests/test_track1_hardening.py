from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import mutate_spatial
from mule_protocol.eval_adapter import (
    evaluate_vision_inspector,
    normalize_bone,
    parse_vision_response,
)
from mule_protocol.temper_schema import (
    VEHICLE_RIG_BRANCH,
    temper_schema_and_weights,
    vehicle_rig_clamp_proposals,
)


def test_normalize_bone_drops_label_and_namespace_prefixes() -> None:
    for raw in ("Bone: wheel_L", "entity:axiom:wheel_l", "geometry.wheel_l", "rig/wheel_l", " WHEEL L "):
        assert normalize_bone(raw) == "wheel_l", raw
    assert normalize_bone(None) is None and normalize_bone("  ") is None


def test_parse_vision_response_strips_think_and_balances_braces() -> None:
    raw = (
        '<think>maybe {"code": "WRONG"}</think>\n```json\n'
        '{"verdict": "reject", "code": "z-fight", "note": "a } b", '
        '"locus": {"entity_or_bone": "bone: Detached Pivot"}}\n```\ntrailing {junk'
    )
    pred, ok = parse_vision_response(raw)
    assert ok and pred["verdict"] == "REJECT" and pred["code"] == "COPLANAR_Z_FIGHT"
    assert pred["locus"]["entity_or_bone"] == "detached_pivot"
    assert parse_vision_response("<think>never closed {\"code\": 1}")[1] is False


def test_vision_grading_matches_prefixed_bone_ids() -> None:
    rows = [{"messages": [{"role": "assistant", "content":
             '{"verdict":"REJECT","code":"DETACHED_HIERARCHY","locus":{"entity_or_bone":"axiom:Rudder"}}'}]}]
    pred = {"verdict": "REJECT", "code": "DETACHED_HIERARCHY", "locus": {"entity_or_bone": "Bone: rudder"}}
    res = evaluate_vision_inspector(rows, holdout_ratio=1.0, predict_fn=lambda r: pred)
    assert res["entity_or_bone_accuracy"] == 1.0


def test_mutate_spatial_main_forwards_crop_to_locus(monkeypatch, tmp_path: Path) -> None:
    seen: dict = {}

    def fake(**kw):
        seen.update(kw)
        return {"ok": True}

    monkeypatch.setattr(mutate_spatial, "mutate_bedrock_corpus", fake)
    assert mutate_spatial.main(["--db", str(tmp_path / "x.sqlite"), "--crop-to-locus"]) == 0
    assert seen["crop_to_locus"] is True and seen["render_som"] is False
    mutate_spatial.main(["--db", str(tmp_path / "x.sqlite")])
    assert seen["crop_to_locus"] is False


def test_vehicle_clamp_proposals_shape() -> None:
    props = {p["error_code"]: p for p in vehicle_rig_clamp_proposals()}
    assert len(props) == 3
    ranges = {k: v for p in props.values() for k, v in p["compile_clamps_default"]["ranges"].items()}
    assert ranges["min_pivot_clearance"][0] == 0.05
    assert ranges["primary_axis_deg"] == [-360.0, 360.0]
    assert ranges["off_axis_drift_deg"] == [-5.0, 5.0]
    assert ranges["articulation_deg"] == [-35.0, 35.0]
    assert all(p["tool_branch"] == VEHICLE_RIG_BRANCH for p in props.values())


def _db(tmp_path: Path, canary_delta: float | None = None) -> Path:
    dbp = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(dbp)
    conn.execute(
        """INSERT INTO adapter_eval_telemetry (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1,
           delta_vs_prod, approved) VALUES ('2026-12-14T00:00:00Z','p','c',0.9,0.0,1)"""
    )
    if canary_delta is not None:
        conn.execute("UPDATE adapter_eval_telemetry SET canary_delta = ?", (canary_delta,))
    conn.commit()
    conn.close()
    return dbp


def test_temper_schema_applies_vehicle_clamps_and_widens_not_overclamps(tmp_path: Path) -> None:
    dbp = _db(tmp_path)
    conn = ensure_rag2_db(dbp)
    # a historical golden asset with a 40 degree rudder: the +-35 clamp must widen, not reject the asset
    conn.execute(
        "INSERT INTO pure_steel (id, tool_name, error_code, title, root_cause_rule, chosen_args_json,"
        " working_json_or_code, promoted_at) VALUES ('gold1',?,?,'t','r',?,?,'2026-12-14')",
        (VEHICLE_RIG_BRANCH, "POSE_FUZZ_FAIL", json.dumps({"articulation_deg": 40, "min_pivot_clearance": 0.2}), "{}"),
    )
    conn.commit()
    conn.close()
    props = tmp_path / "p.json"
    props.write_text(json.dumps({"proposals": []}), encoding="utf-8")
    out = tmp_path / "clamps.json"
    res = temper_schema_and_weights(db_path=dbp, proposals_path=props, out_clamps_path=out)
    assert res["ok"] and res["proposals"]["applied"] == 3 and res["proposals"]["quarantined"] == 0
    assert res["proposals"]["widened"] == 1
    active = json.loads(out.read_text(encoding="utf-8"))["active"]
    art = active[f"{VEHICLE_RIG_BRANCH}:POSE_FUZZ_FAIL_ARTICULATED_SURFACE"]
    assert art["compile_clamps_default"]["ranges"]["articulation_deg"] == [-35.0, 40.0]
    off = temper_schema_and_weights(db_path=dbp, proposals_path=props, out_clamps_path=tmp_path / "c2.json",
                                    include_vehicle_clamps=False)
    assert off["proposals"]["applied"] == 0


def test_temper_schema_canary_drift_blocks_vehicle_clamps(tmp_path: Path) -> None:
    dbp = _db(tmp_path, canary_delta=-0.05)
    props = tmp_path / "p.json"
    props.write_text(json.dumps({"proposals": []}), encoding="utf-8")
    res = temper_schema_and_weights(db_path=dbp, proposals_path=props, out_clamps_path=tmp_path / "c.json")
    assert res["ok"] is False and res["reason"] == "canary_drift_exceeded" and res["applied"] == 0
    assert not (tmp_path / "c.json").exists()


def test_record_eval_telemetry_persists_canary_delta(tmp_path: Path) -> None:
    from mule_protocol.eval_adapter import record_eval_telemetry

    dbp = tmp_path / "t.sqlite"
    for delta in (-0.2, None):
        record_eval_telemetry(prod_adapter="p", cand_adapter="c", overall_pass_at_1=0.5, delta_vs_prod=0.0,
                              approved=False, spatial_scores={}, db_path=dbp, canary_delta=delta)
    conn = ensure_rag2_db(dbp)
    rows = [r[0] for r in conn.execute("SELECT canary_delta FROM adapter_eval_telemetry ORDER BY id")]
    conn.close()
    assert rows == [-0.2, None]
    props = tmp_path / "p.json"
    props.write_text(json.dumps({"proposals": []}), encoding="utf-8")
    assert temper_schema_and_weights(db_path=dbp, proposals_path=props, out_clamps_path=tmp_path / "c.json")["ok"] is True  # latest row NULL
