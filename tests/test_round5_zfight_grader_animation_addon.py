import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mule_protocol import constrain as C  # noqa: E402
from mule_protocol.eval_adapter import score_text_generation  # noqa: E402
from mule_protocol.ticket import synthesize_patch_from_ticket  # noqa: E402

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
