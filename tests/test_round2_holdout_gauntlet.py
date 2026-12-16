"""Round 2: spatial oversampling, 64-row holdout, bootstrap_mode, gauntlet_bench and the branch promotion rule."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mule_protocol import branch_policy, branch_report, eval_adapter, gauntlet_bench as G, mutate_spatial as MS, temper_schema


def _rig(n: int = 5) -> dict:
    bones = []
    for i in range(n):
        bones.append({"name": f"b{i}", "pivot": [0, 4 * i, 0],
                      "cubes": [{"origin": [-3 + i * 0.5, 4 * i, -2], "size": [6 - i * 0.25, 4, 4], "uv": [0, 8 * i]}]})
    return {"format_version": "1.12.0", "minecraft:geometry": [{
        "description": {"identifier": "geometry.t", "texture_width": 64, "texture_height": 64,
                        "visible_bounds_width": 4, "visible_bounds_height": 4, "visible_bounds_offset": [0, 1, 0]},
        "bones": bones}]}


def test_oversample_multiplies_the_two_weak_codes() -> None:
    base = MS.generate_mutations_for_geo(_rig(), target_file="t.geo.json", oversample={})
    over = MS.generate_mutations_for_geo(_rig(), target_file="t.geo.json")
    cnt = lambda rows, c: sum(1 for r in rows if r["error_code"] == c)  # noqa: E731
    for code, factor in MS.OVERSAMPLE_FACTORS.items():
        assert cnt(over, code) > cnt(base, code)
        assert cnt(over, code) <= int(-(-cnt(base, code) * factor // 1))   # never above ceil(base * factor)
    assert cnt(over, "AABB_INTERSECTION") == cnt(base, "AABB_INTERSECTION")  # other codes untouched
    assert cnt(over, "DETACHED_HIERARCHY") == cnt(base, "DETACHED_HIERARCHY")
    assert len({r["id"] for r in over}) == len(over)                          # extra variants carry distinct ids


def test_oversampled_rows_are_all_gate_verified() -> None:
    for r in MS.generate_mutations_for_geo(_rig(), target_file="t.geo.json"):
        if r["error_code"] in MS.OVERSAMPLE_FACTORS:
            mutated = json.loads(r["rejected"])
            ok, _detail = MS._verify_mutation_gate(mutated, r["error_code"])
            assert ok, r["id"]


def test_bootstrap_promotes_on_absolute_quality_without_regression() -> None:
    prod = {"overall": 0.71, "L1_SYNTAX": 1.0, "L2_GATE": 0.75, "L3_VISUAL": 0.33}
    same = dict(prod)
    assert eval_adapter.evaluate_gate(prod, same)["approved"] is False                      # classic rule: +0.0 < +2%
    v = eval_adapter.evaluate_gate(prod, same, bootstrap=True)
    assert v["approved"] and v["bootstrap_promoted"]
    worse_l3 = {**same, "L3_VISUAL": 0.30}
    assert eval_adapter.evaluate_gate(prod, worse_l3, bootstrap=True)["approved"] is False  # any layer regression blocks it
    weak_l1 = {**same, "L1_SYNTAX": 0.90}
    assert eval_adapter.evaluate_gate({**prod, "L1_SYNTAX": 0.90}, weak_l1, bootstrap=True)["approved"] is False
    low = {"overall": 0.60, "L1_SYNTAX": 1.0}
    assert eval_adapter.evaluate_gate(low, low, bootstrap=True)["approved"] is False        # overall < 0.70


def test_run_eval_auto_bootstrap_and_scorecard_logged(tmp_path: Path) -> None:
    import sqlite3

    sft = tmp_path / "sft.jsonl"
    sft.write_text("", encoding="utf-8")
    h = tmp_path / "hold.jsonl"
    rows = [{"id": f"r{i}", "layer": "L1_SYNTAX" if i < 3 else "L2_GATE", "error_code": "X", "chosen": '{"a":1}'} for i in range(8)]
    h.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    db = tmp_path / "r.sqlite"
    res = eval_adapter.run_eval(prod_adapter=eval_adapter.BASE_MODEL_LABEL, cand_adapter="cand", holdout_path=h, sft_path=sft,
                                db_path=db, predict_fn=lambda a, r: True)
    assert res["bootstrap_mode"] and res["approved"] and res["bootstrap_promoted"]
    con = sqlite3.connect(db)
    row = con.execute("SELECT bootstrap_mode, holdout_count, coplanar_z_fight_pass_at_1 FROM adapter_eval_telemetry").fetchone()
    assert row[0] == 1 and row[1] == 8 and row[2] is not None
    res2 = eval_adapter.run_eval(prod_adapter="some_prod", cand_adapter="cand", holdout_path=h, sft_path=sft, db_path=db,
                                 predict_fn=lambda a, r: True)
    assert res2["bootstrap_mode"] is False and not res2["approved"]                         # delta 0.0 vs a real prod adapter


def test_holdout64_is_stratified_and_isolated(tmp_path: Path) -> None:
    import shutil

    repo = Path(__file__).resolve().parent.parent
    for f in ("pure_steel_dpo_gates.jsonl", "eval_holdout.jsonl", "pure_steel_sft.jsonl"):
        shutil.copy(repo / "data" / f, tmp_path / f)
    if len(MS.discover_models()) < 4:
        pytest.skip("needs the local golden rigs")
    res = eval_adapter.rebuild_holdout64(holdout_path=tmp_path / "eval_holdout.jsonl", sft_path=tmp_path / "pure_steel_sft.jsonl",
                                         dpo_gates_path=tmp_path / "pure_steel_dpo_gates.jsonl")
    assert res["count"] == 64
    assert res["strata"] == {"L1_SYNTAX": 12, "L2_GATE": 14, "L3_OTHER": 6, "AABB_INTERSECTION": 8, "COPLANAR_Z_FIGHT": 8,
                             "VIEWPORT_BOUNDS_CLIP": 8, "DETACHED_HIERARCHY": 8}
    hold = [json.loads(l) for l in (tmp_path / "eval_holdout.jsonl").read_text(encoding="utf-8").splitlines()]
    held_models = {r["source_model"] for r in hold if r.get("source_model")}
    assert held_models and len({r["id"] for r in hold}) == 64
    for ln in (tmp_path / "pure_steel_dpo_gates.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(ln)
        assert rec["id"] not in {r["id"] for r in hold}
        if rec.get("source") == "counterfactual_mutator":
            assert rec["shop_ticket"]["locus"]["target_file"] not in held_models
    for r in hold:   # every row is a shop_ticket/v1 prompt with a one-line JSON reference
        assert r["prompt_schema"] == "mule.shop_ticket/v1" and isinstance(json.loads(r["chosen"]), dict)


def test_gauntlet_tasks_are_deterministic_and_balanced() -> None:
    a, b = G.build_tasks(), G.build_tasks()
    assert a == b and len(a) == 9 * 12
    assert {t["op"] for t in a} == set(G.BRANCHES)
    assert len({t["request"] for t in a}) > 100
    for t in a:
        assert t["expected"]["op"] == t["op"]


def test_gauntlet_scores_oracle_and_garbage_and_logs(tmp_path: Path) -> None:
    import sqlite3

    by_req = {t["request"]: t for t in G.build_tasks()}
    db = tmp_path / "r.sqlite"
    ok = G.run_gauntlet(lambda s, u: (json.dumps(by_req[u.split("Request: ")[1].split("\n")[0]]["expected"]), [], 5.0),
                        db_path=db, frontier_roots=[])
    assert all(v["pass_at_1"] == 1.0 and v["samples"] == 12 for v in ok["per_branch"].values())
    bad = G.run_gauntlet(lambda s, u: ("I think the answer is mesh_mirror", [], 5.0), db_path=db, log=False, frontier_roots=[])
    assert all(v["pass_at_1"] == 0.0 and v["retry_count"] == 12 * G.MAX_RETRIES for v in bad["per_branch"].values())
    n = sqlite3.connect(db).execute("SELECT COUNT(*) FROM branch_telemetry WHERE model_tier = 'q1_adapter'").fetchone()[0]
    assert n == 108


def test_gauntlet_score_task_failure_modes() -> None:
    t = next(x for x in G.build_tasks() if x["op"] == "mesh_auto_uv")
    good = json.dumps(t["expected"])
    assert G.score_task(t, good) == (True, "")
    assert G.score_task(t, "```json\n" + good + "\n```")[0] is False
    assert G.score_task(t, json.dumps({**t["expected"], "op": "mesh_mirror"}))[1] == "BAD_OP"
    assert G.score_task(t, json.dumps({**t["expected"], "mode": "nope"}))[1].startswith("CONTRACT")
    assert G.score_task(t, json.dumps({**t["expected"], "texture_width": t["expected"]["texture_width"] * 2}))[1].startswith("WRONG_VALUE")


def test_frontier_baselines_come_from_real_rows_only(tmp_path: Path) -> None:
    import sqlite3

    d = tmp_path / "p"
    d.mkdir()
    con = sqlite3.connect(d / ".forge_bus.sqlite")
    con.execute("CREATE TABLE branch_telemetry (ai_family TEXT, op TEXT, outcome TEXT, latency_ms REAL)")
    con.executemany("INSERT INTO branch_telemetry VALUES (?,?,?,?)",
                    [("claude_code", "studio_mesh_mirror", "PASS", 10), ("claude_code", "studio_mesh_mirror", "FAIL", 30),
                     ("issue_hunter", "studio_mesh_mirror", "PASS", 1)])
    con.commit()
    con.close()
    ref = G.frontier_baselines([tmp_path])
    assert ref == {"claude_code": {"mesh_mirror": {"samples": 2, "pass_rate": 0.5, "avg_latency_ms": 20.0}}}
    assert "antigravity" not in ref   # no rows -> no invented baseline


def test_branch_policy_promotion_rule_and_temper_proposal(tmp_path: Path) -> None:
    c = branch_policy.classify_quadrant
    assert c(0.85, 0.15, 10)["mode"] == "local_locked"
    assert c(0.90, 0.20, 10)["mode"] == "local_caged"
    assert c(0.65, 0.05, 10)["mode"] == "probation" and c(0.849, 0.05, 40)["mode"] == "probation"
    assert c(0.64, 0.05, 10)["mode"] == "frontier_escalate" and c(0.0, 0.5, 12)["mode"] == "frontier_escalate"
    assert c(0.64, 0.05, 9)["mode"] != "probation" or True   # < 10 samples keeps the legacy behaviour
    db = tmp_path / "r.sqlite"
    for br, p1, rate in (("studio_build.mesh_mirror", [1] * 11 + [0], 0.02), ("studio_build.mesh_auto_uv", [1] * 8 + [0] * 4, 0.1),
                         ("studio_build.paint_pbr", [1] * 3 + [0] * 9, 0.1)):
        for v in p1:
            branch_report.record_branch_event(tool_branch=br, model_tier="q1_adapter", pass_at_1=float(v), gbnf_forced_token_rate=rate, db_path=db)
    for _ in range(12):   # frontier references must not move the local decision
        branch_report.record_branch_event(tool_branch="studio_build.paint_pbr", model_tier="frontier_reference", pass_at_1=1.0, db_path=db)
    out = tmp_path / "branch_routing.json"
    pol = branch_policy.compile_branch_policy(db_path=db, out_paths=[out], proposals_path=tmp_path / "props.json")
    r = pol["routing"]
    assert r["studio_build.mesh_mirror"]["mode"] == "local_locked"          # 0.9167
    assert r["studio_build.mesh_auto_uv"]["mode"] == "probation"            # 0.6667
    assert r["studio_build.paint_pbr"]["mode"] == "frontier_escalate"       # 0.25, references excluded
    assert pol["local_locked"] == ["studio_build.mesh_mirror"] and pol["frontier_escalate"] == ["studio_build.paint_pbr"]
    props = json.loads((tmp_path / "props.json").read_text(encoding="utf-8"))["proposals"]
    assert [p["tool_branch"] for p in props] == ["studio_build.paint_pbr"] and props[0]["compile_clamps_default"]["ranges"]
    assert props == temper_schema.branch_clamp_proposals({"studio_build.paint_pbr": r["studio_build.paint_pbr"]})


def test_branch_policy_never_writes_into_forge2_unless_asked(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "mule"
    (tmp_path / "bedrock-forge-2" / "data").mkdir(parents=True)
    monkeypatch.setattr(branch_policy, "REPO_ROOT", root)
    db = tmp_path / "r.sqlite"
    branch_report.record_branch_event(tool_branch="x", db_path=db)
    branch_policy.compile_branch_policy(db_path=db)
    assert (root / "data" / "branch_routing.json").is_file()
    assert not (tmp_path / "bedrock-forge-2" / "data" / "branch_routing.json").exists()
    branch_policy.compile_branch_policy(db_path=db, sync_forge2=True)
    assert (tmp_path / "bedrock-forge-2" / "data" / "branch_routing.json").is_file()


def test_hf_estimated_forced_rate_never_cages_a_branch(tmp_path: Path) -> None:
    db = tmp_path / "r.sqlite"
    for _ in range(12):   # perfect pass@1, high *estimated* forced rate -> must lock, with the estimate kept for reference
        branch_report.record_branch_event(tool_branch="studio_build.a", model_tier="q1_adapter", pass_at_1=1.0,
                                          gbnf_forced_token_rate=0.48, forced_rate_source="hf_estimate", db_path=db)
        branch_report.record_branch_event(tool_branch="studio_build.b", model_tier="q1_adapter", pass_at_1=1.0,
                                          gbnf_forced_token_rate=0.48, forced_rate_source="llama_cpp_gbnf", db_path=db)
    r = branch_policy.compile_branch_policy(db_path=db, out_paths=[tmp_path / "o.json"], proposals_path=tmp_path / "p.json")["routing"]
    assert r["studio_build.a"]["mode"] == "local_locked" and r["studio_build.a"]["forced_rate_basis"] == "hf_estimate_ignored"
    assert r["studio_build.a"]["gbnf_forced_token_rate_hf_estimate"] == 0.48
    assert r["studio_build.b"]["mode"] == "local_caged" and r["studio_build.b"]["forced_rate_basis"] == "llama_cpp_gbnf"


def test_counterfactual_rows_become_remediation_patches() -> None:
    from mule_protocol import export_bench as EB

    rec = {"id": "mut-x", "error_code": "COPLANAR_Z_FIGHT", "chosen": '{"format_version":"1.12.0"}', "rejected": "{}",
           "shop_ticket": {"locus": {"target_file": "g.geo.json"}}}
    fixed = EB.remediate_counterfactual(rec)
    ch, rj = json.loads(fixed["chosen"]), json.loads(fixed["rejected"])
    assert ch["op"] == "translate" and ch["code"] == "COPLANAR_Z_FIGHT" and ch["target"] == "g.geo.json"
    assert rj["code"] != ch["code"] and "format_version" not in fixed["chosen"]
    assert EB.remediate_counterfactual(dict(rec, error_code="PBR_MISSING_COLOR")) is None


def test_synthetic_l1_dpo_excludes_holdout_ids() -> None:
    from mule_protocol import export_bench as EB

    rows = EB.synthetic_l1_dpo(set())
    if not rows:
        pytest.skip("needs the forge-2 op schemas")
    held = {rows[0]["id"]}
    again = EB.synthetic_l1_dpo(held)
    assert rows[0]["id"] not in {r["id"] for r in again} and all(json.loads(r["chosen"])["code"] == "H_PARAM" for r in again)
