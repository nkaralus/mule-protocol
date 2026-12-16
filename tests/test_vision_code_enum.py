from __future__ import annotations

from mule_protocol import eval_adapter as E
from mule_protocol.constrain import vision_response_gbnf
from mule_protocol.gauntlet_bench import run_vision_leg


def _row(i, code):
    import json
    return {"id": i, "view": "sheet", "messages": [{"role": "assistant", "content": json.dumps(
        {"verdict": "REJECT", "code": code, "locus": {"entity_or_bone": "shaft"}})}]}


def test_legacy_engine_codes_fold_onto_canonical():
    assert E.normalize_defect_code("Z_FIGHTING") == "COPLANAR_Z_FIGHT"
    assert E.normalize_defect_code("scale-bound-fail") == "VIEWPORT_BOUNDS_CLIP"
    assert E.normalize_defect_code("HIERARCHY_CYCLE_OR_ORPHAN") == "DETACHED_HIERARCHY"
    assert E.normalize_defect_code("eye relief") == "EYE_RELIEF_VIOLATION"
    assert E.normalize_defect_code("CLEAN") is None


def test_enum_covers_contract_and_dataset_codes():
    for c in ("CLEAN", "AABB_INTERSECTION", "COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "DETACHED_HIERARCHY", "EYE_RELIEF_VIOLATION",
              "PIVOT_SOCKET_DETACH", "MIRROR_INFLATE_TRAP", "UV_BLEED_OVERLAP"):
        assert c in E.VISION_ENUM_CODES
    assert E.vision_code_in_enum("Z_FIGHTING") and E.vision_code_in_enum(None)
    assert not E.vision_code_in_enum("TOTALLY_MADE_UP")


def test_grader_separates_out_of_enum_from_wrong_code_and_records_trace():
    rows = [_row("a", "COPLANAR_Z_FIGHT"), _row("b", "VIEWPORT_BOUNDS_CLIP"), _row("c", "AABB_INTERSECTION")]
    preds = {"a": {"code": "Z_FIGHTING"}, "b": {"code": "AABB_INTERSECTION"}, "c": {"code": "BANANA"}}
    res = run_vision_leg(lambda r: preds[r["id"]], rows, log=False, session="t")
    assert res["pass_at_1"] == round(1 / 3, 4)
    assert res["top_faults"] == {"WRONG_CODE": 1, "OUT_OF_ENUM": 1}
    assert [m["fault"] for m in res["misses"]] == ["WRONG_CODE", "OUT_OF_ENUM"]
    assert res["misses"][0]["expected_code"] == "VIEWPORT_BOUNDS_CLIP" and res["misses"][0]["predicted_code"] == "AABB_INTERSECTION"


def test_vision_gbnf_closes_the_code_enum():
    g = vision_response_gbnf(E.VISION_ENUM_CODES, ["shaft", "tip"])
    assert g.startswith("root ::=") and '"\\"EYE_RELIEF_VIOLATION\\""' in g and '"\\"none\\""' in g
    assert "BANANA" not in g


def test_vision_predict_is_grammar_constrained_by_default(monkeypatch):
    from mule_protocol import verify_gguf as V
    sent = []
    monkeypatch.setattr(V, "_post", lambda url, body: sent.append(body) or {"choices": [{"message": {"content": '{"code": "CLEAN"}'}}]})
    monkeypatch.setattr(V.E, "build_blind_vision_prompt", lambda *a, **k: {"image": __file__})
    monkeypatch.setattr(V.E, "vision_prompt_text", lambda b: "q")
    row = {"image": __file__, "neutral_spec": {}}
    V._vision_gguf_predict("http://x")(row)
    V._vision_gguf_predict("http://x", grammar=None)(row)
    V._vision_gguf_predict("http://x", grammar="root ::= \"x\"")(row)
    assert sent[0]["grammar"] == V.canonical_vision_grammar() and all(c in sent[0]["grammar"] for c in E.VISION_ENUM_CODES)
    assert "grammar" not in sent[1] and sent[2]["grammar"] == 'root ::= "x"'
