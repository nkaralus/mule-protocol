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
    assert not ok and fault.startswith("CONTRACT:") and "exactly one" in fault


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
