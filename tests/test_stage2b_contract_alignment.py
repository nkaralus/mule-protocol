from __future__ import annotations

import json

from mule_protocol import gauntlet_bench as G
from mule_protocol.branch_policy import classify_quadrant

BF2_MIRROR_KEYS = {"model", "bones", "side", "about", "overwrite", "uv_flip"}  # bedrock-forge-2 mesh_compiler.MIRROR_KEYS


def _score(op, i, mutate):
    t = G.build_tasks((op,), 12)[i]
    ans = mutate(dict(t["expected"]))
    return G.score_task(t, json.dumps(ans))


def test_mesh_mirror_tasks_are_satisfiable_under_the_engine_rule():
    for t in G.build_tasks(("mesh_mirror",), 12):
        exp = t["expected"]
        assert ("bones" in exp) != ("side" in exp), "forge-2 refuses bones+side together"
        assert set(exp) - {"op"} <= BF2_MIRROR_KEYS
        assert G.score_task(t, json.dumps(exp)) == (True, "")


def test_mesh_mirror_bones_plus_side_is_a_contract_fault_not_wrong_value():
    ok, fault = _score("mesh_mirror", 0, lambda a: {**a, "side": "left"})
    assert not ok and fault.startswith("CONTRACT:")  # refused by the contract oneOf or the engine rule, never WRONG_VALUE


def test_archetype_engine_aliases_grade_like_canonical_keys():
    def alias(a):
        a["template"] = a.pop("archetype")  # name stays: the forge-2 schema may require it
        return a
    assert _score("compile_geo_archetype", 3, alias) == (True, "")
    ok, fault = _score("compile_geo_archetype", 3, lambda a: {**a, "params": {}})
    assert not ok and fault.startswith("CONTRACT:")  # still closed: unknown keys stay a contract fault


def test_contract_prompt_carries_the_rules():
    assert "exactly one of `bones`" in G.contract_prompt("mesh_mirror")
    assert "`name` (not rig)" in G.contract_prompt("compile_geo_archetype")


def test_compile_geo_part_is_ready_to_lock_and_small_n_stays_probation():
    assert classify_quadrant(1.0, 0.0, 12)["mode"] == "local_locked"
    assert classify_quadrant(1.0, 0.0, 9)["mode"] == "probation"
    assert classify_quadrant(1.0, 0.0)["mode"] == "local_locked"


def test_text_leg_records_miss_trace():
    gen = lambda system, user: ('{"op": "mesh_mirror", "model": "x"}', [], 1.0)  # noqa: E731
    res = G.run_gauntlet(gen, branches=("mesh_mirror",), per_branch=2, log=False, frontier_roots=[])
    m = res["per_branch"]["mesh_mirror"]["misses"]
    assert len(m) == 2 and m[0]["fault"].startswith("CONTRACT:") and m[0]["first_text"].startswith("{")


def test_mesh_mirror_schema_is_oneof_bones_xor_side():
    import jsonschema
    t = G.build_tasks(("mesh_mirror",), 1)[0]
    schema = G.task_grammar(t)["json_schema"]
    assert schema["oneOf"] == [{"required": ["bones"]}, {"required": ["side"]}]
    assert "bones" not in schema["required"] and "side" not in schema["required"]
    v = jsonschema.Draft202012Validator(schema)
    base = {k: val for k, val in t["expected"].items() if k != "bones"}
    assert v.is_valid({**base, "bones": ["arm_left"]})
    assert v.is_valid({**base, "side": "left"})
    assert not v.is_valid({**base, "bones": ["arm_left"], "side": "left"})
    assert not v.is_valid(base)
    assert "oneOf" in G.contract_prompt("mesh_mirror") and "never both" in G.contract_prompt("mesh_mirror")
    assert "oneOf" not in G.task_grammar(G.build_tasks(("compile_geo_part",), 1)[0])["json_schema"]


def test_compile_geo_prompt_states_patterns_closed_keys_and_joint_tolerance():
    prompt = G.contract_prompt("compile_geo")
    assert "^[a-z][a-z0-9_]{0,31}$" in prompt and "additionalProperties: false" in prompt
    assert "joint_tolerance" in prompt  # in the property list (forge-2 9e31a19 schema) and in the note


def test_compile_geo_miss_persists_exact_fault_and_payload_but_keeps_short_code():
    bad = '{"op": "compile_geo", "rig": "Wyvern", "out": "wyvern_geo.geo.json", "spec": {"x": 1}}'
    gen = lambda system, user: (bad, [], 1.0)  # noqa: E731
    res = G.run_gauntlet(gen, branches=("compile_geo",), per_branch=1, log=False, frontier_roots=[])
    b = res["per_branch"]["compile_geo"]
    m = b["misses"][0]
    assert b["top_faults"] == {"CONTRACT": 1}  # aggregation key is still the short code
    assert m["fault"].startswith("CONTRACT:") and m["fault_detail"] == m["fault"] and len(m["fault_detail"]) > len("CONTRACT:")
    assert m["payload"]["rig"] == "Wyvern" and m["final_fault"].startswith("CONTRACT:") and m["final_text"].startswith("{")
    ok, fault = G.score_task({"op": "compile_geo", "expected": {}}, '{"op": "compile_geo", "rig": "wyvern", "joint_tolerance": 0.5}')
    assert ok, fault
