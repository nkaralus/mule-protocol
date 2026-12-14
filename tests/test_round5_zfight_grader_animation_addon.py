import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mule_protocol import constrain as C  # noqa: E402
from mule_protocol.eval_adapter import score_text_generation  # noqa: E402
from mule_protocol.ticket import (  # noqa: E402
    ANIMATION_CODES, CANONICAL_FAULT_CODES, CROSS_ADDON_CODES, UNIFIED_SPATIAL_CODES, map_spatial_fault_code,
    synthesize_patch_from_ticket,
)

REF = {"action": "patch_rig", "op": "translate", "target": "pack_RP/models/entity/steam_arc_gauntlet_fp.geo.json",
       "code": "COPLANAR_Z_FIGHT", "delta": [0.004, 0.0, 0.0], "min_separation_px": 0.002}
ROW = {"id": "pure-x", "error_code": "Z_FIGHTING", "gate": "Z_FIGHTING", "prompt_schema": "mule.shop_ticket/v1",
       "chosen": json.dumps(REF)}
TICKET = {"fault": {"code": "Z_FIGHTING"}, "locus": {"entity_or_bone": REF["target"]}, "remediation": {"computed_valid_patch": None}}


def ok(text):
    return score_text_generation(ROW, text)["ok"]


def test_reference_and_computed_patch_both_grade_pass():
    assert ok(json.dumps(REF))
    computed = synthesize_patch_from_ticket(TICKET)  # op offset_coplanar_face, code Z_FIGHTING
    assert computed["code"] == "Z_FIGHTING" and computed["op"] == "offset_coplanar_face"
    assert ok(json.dumps(computed))


def test_coplanar_fold_is_narrow():
    assert not ok(json.dumps({**REF, "op": "scale"}))
    assert not ok(json.dumps({**REF, "target": "pack_RP/models/entity/other.geo.json"}))
    assert not ok(json.dumps({**REF, "code": "AABB_INTERSECTION"}))
    assert not ok(json.dumps({**REF, "action": "apply_guard"}))
    # no cross-family folding: an engine bound code never equals the unified viewport code
    row = {**ROW, "chosen": json.dumps({"action": "patch_rig", "op": "clamp", "target": "t", "code": "SCALE_BOUND_FAIL"})}
    assert not score_text_generation(row, json.dumps({"action": "patch_rig", "op": "clamp", "target": "t", "code": "VIEWPORT_BOUNDS_CLIP"}))["ok"]


def test_full_geometry_answer_still_fails():
    assert not ok(json.dumps({"format_version": "1.12.0", "minecraft:geometry": []}))


def test_canonical_codes_map_exactly_and_unified_tuple_is_unchanged():
    assert UNIFIED_SPATIAL_CODES == ("AABB_INTERSECTION", "COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "DETACHED_HIERARCHY")
    for c in CROSS_ADDON_CODES + ANIMATION_CODES:
        assert map_spatial_fault_code(c) == c
        assert c in CANONICAL_FAULT_CODES
    assert len(CROSS_ADDON_CODES) == 5 and len(ANIMATION_CODES) == 3
    assert map_spatial_fault_code("duplicate_uuid") == "MANIFEST_UUID_COLLISION"
    assert map_spatial_fault_code("GIMBAL_LOCK") == "ANIMATION_GIMBAL_LOCK"
    assert map_spatial_fault_code("Z_FIGHTING") == "COPLANAR_Z_FIGHT"
    assert map_spatial_fault_code("SCALE_BOUND_FAIL") == "VIEWPORT_BOUNDS_CLIP"


def test_animation_validator_codes():
    good = {"loop": True, "animation_length": 1.0, "bones": {"arm_l": {"rotation": {"0.0": [10, 0, 0], "0.5": {"post": [20, 0, 0], "lerp_mode": "catmullrom"}}}}}
    assert C.validate_animation_block(good) == []
    gimbal = {"bones": {"arm_l": {"rotation": {"0.0": [90, 0, 0]}}}}
    assert [f["code"] for f in C.validate_animation_block(gimbal)] == ["ANIMATION_GIMBAL_LOCK"]
    assert [f["code"] for f in C.validate_animation_block({"bones": {"a": {"position": [0, 999, 0]}}})] == ["ANIMATION_KEYFRAME_INVALID"]
    assert C.validate_animation_block({"bones": {"a": {"rotation": {"0.0": {"post": [0, 0, 0], "lerp_mode": "spline"}}}}})[0]["code"] == "ANIMATION_KEYFRAME_INVALID"
    assert C.validate_animation_block({"loop": "yes", "bones": {"a": {"scale": [1, 1, 1]}}})[0]["code"] == "ANIMATION_KEYFRAME_INVALID"
    assert C.validate_animation_block({"animation_length": 1, "bones": {"a": {"scale": {"2.0": [1, 1, 1]}}}})[0]["code"] == "ANIMATION_KEYFRAME_INVALID"
    coll = {"bones": {"Arm": {"scale": [1, 1, 1]}, "arm": {"scale": [1, 1, 1]}}}
    assert [f["code"] for f in C.validate_animation_block(coll)] == ["ANIMATION_POSE_COLLISION"]
    assert C.validate_animation_block([]) [0]["code"] == "ANIMATION_KEYFRAME_INVALID"


def _closed(grammar):
    rules = dict(re.findall(r"^([a-z0-9-]+) ::= (.*)$", grammar, re.M))
    assert "root" in rules
    for body in rules.values():
        body = re.sub(r'"(?:[^"\\]|\\.)*"|\[(?:[^\]\\]|\\.)*\]', " ", body)
        for ref in re.findall(r"[a-z][a-z0-9-]*", body):
            assert ref in rules, ref
    return rules


def test_animation_grammar_is_closed_and_bone_enum_exact():
    g = C.compile_animation_gbnf(["arm_l", "head"])
    rules = _closed(g)
    assert rules["bone"] == '"\\"arm_l\\"" | "\\"head\\""'
    for ch in C.ANIMATION_CHANNELS:
        assert f"n-{ch}" in rules
    assert '"\\"lerp_mode\\""' in g and '"\\"hold_on_last_frame\\""' in g
    only_rot = C.compile_animation_gbnf(["a"], channels=("rotation",))
    assert "n-position" not in only_rot
    try:
        C.compile_animation_gbnf(["a"], channels=("shear",))
        assert False
    except ValueError:
        pass


def test_cross_addon_patch_validator_and_grammar():
    good = {"action": "patch_addon", "op": "regenerate_uuid", "target": "BP/manifest.json", "code": "MANIFEST_UUID_COLLISION",
            "value": "123e4567-e89b-12d3-a456-426614174000"}
    assert C.validate_cross_addon_patch(good, "MANIFEST_UUID_COLLISION") == []
    assert C.validate_cross_addon_patch({**good, "value": "not-a-uuid"})
    assert C.validate_cross_addon_patch({**good, "op": "rename_identifier"})
    assert C.validate_cross_addon_patch({**good, "target": "../../etc/passwd"})
    assert C.validate_cross_addon_patch({**good, "code": "AABB_INTERSECTION"})
    assert C.validate_cross_addon_patch(good, "DUPLICATE_IDENTIFIER")
    assert C.validate_cross_addon_patch({"code": "DUPLICATE_IDENTIFIER", "action": "patch_addon", "op": "rename_identifier",
                                         "target": "BP/entities/x.json", "value": "bad ident"})
    pinned = C.compile_cross_addon_patch_gbnf("SCRIPT_API_MISMATCH", ["BP/manifest.json"])
    rules = _closed(pinned)
    assert "SCRIPT_API_MISMATCH" in rules["pair"] and "align_script_api" in rules["pair"] and "MANIFEST" not in rules["pair"]
    assert rules["file"] == '"\\"BP/manifest.json\\""'
    anyg = _closed(C.compile_cross_addon_patch_gbnf())
    for code in CROSS_ADDON_CODES:
        assert code in anyg["pair"]
    try:
        C.compile_cross_addon_patch_gbnf("AABB_INTERSECTION")
        assert False
    except ValueError:
        pass


def test_session_grammar_code_family_is_bidirectional():
    t = {"fault": {"code": "Z_FIGHTING"}, "locus": {"entity_or_bone": "head"}}
    g = C.compile_session_gbnf(t)
    assert '"\\"Z_FIGHTING\\""' in g and '"\\"COPLANAR_Z_FIGHT\\""' in g


def test_smelt_all_with_scratch_db_never_writes_live_routing(tmp_path, monkeypatch):
    from mule_protocol import branch_policy, smelt

    seen = {}
    real = branch_policy.compile_branch_policy
    monkeypatch.setattr(branch_policy, "compile_branch_policy", lambda **kw: seen.update(kw) or real(**kw))
    sdir = tmp_path / "s"
    sdir.mkdir()
    smelt.smelt_all(scrapyard_dir=sdir, usage_log_path=tmp_path / "none.jsonl", db_path=tmp_path / "rag.sqlite")
    assert seen["out_paths"] == [tmp_path / "branch_routing.json"]
    assert (tmp_path / "branch_routing.json").is_file()
