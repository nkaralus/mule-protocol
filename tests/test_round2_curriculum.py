from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import export_bench
from mule_protocol.branch_policy import CAGED_WEIGHT, classify_quadrant, load_caged_keys

FLAGSHIP = r"C:\Users\Nkara\air-ship-mincraft-addon"
OTHER = r"C:\Users\Nkara\some-other-addon"


def _seed(tmp_path: Path, canary_delta: float | None = None, miss: float = 0.5) -> Path:
    db = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(db)
    for i, (tool, repo, code) in enumerate([
        ("caged.branch", OTHER, "L2_GATE_X"),
        ("plain.branch", OTHER, "L2_GATE_Y"),
        ("plain.branch", FLAGSHIP, "L2_GATE_Z"),
        ("syntax.branch", OTHER, "L1_SLOT_SYNTAX"),
    ]):
        conn.execute("INSERT INTO bloom_steel (id, tool_name, repo_path, created_at) VALUES (?,?,?,'2026-12-14')",
                     (f"b{i}", tool, repo))
        conn.execute(
            "INSERT INTO pure_steel (id, bloom_id, tool_name, error_code, title, root_cause_rule, chosen_args_json,"
            " rejected_args_json, promoted_at) VALUES (?,?,?,?,'t','r','{\"action\":\"patch_rig\",\"op\":\"clamp_into_bounds\",\"target\":\"m.geo.json\",\"code\":\"VIEWPORT_BOUNDS_CLIP\"}','{\"bad\":1}','2026-12-14')",
            (f"p{i}", f"b{i}", tool, code))
    conn.execute(
        "INSERT INTO adapter_eval_telemetry (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod,"
        " approved, aabb_intersection_miss_rate) VALUES ('2026-12-14T00:00:00Z','p','c',0.9,0,1,?)", (miss,))
    if canary_delta is not None:
        conn.execute("UPDATE adapter_eval_telemetry SET canary_delta = ?", (canary_delta,))
    conn.commit()
    conn.close()
    return db


def _routing(tmp_path: Path) -> Path:
    p = tmp_path / "branch_routing.json"
    p.write_text(json.dumps({"routing": {
        "caged.branch": {"mode": "local_caged"}, "plain.branch": {"mode": "local_locked"}}}), encoding="utf-8")
    return p


def _rows(p: Path) -> dict:
    return {r["id"]: r for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}


def test_q2_requires_ten_samples_and_exposes_keys(tmp_path: Path) -> None:
    assert classify_quadrant(0.9, 0.3, 10)["mode"] == "local_caged"
    assert classify_quadrant(0.9, 0.3, 10)["weight_multiplier"] == CAGED_WEIGHT == 2.0
    assert classify_quadrant(0.9, 0.3, 9)["mode"] == "probation"
    assert load_caged_keys(_routing(tmp_path)) == {"caged.branch"}
    assert load_caged_keys(tmp_path / "missing.json") == set()


def test_q2_local_caged_2x_tag_in_sft_and_dpo(tmp_path: Path) -> None:
    db = _seed(tmp_path)
    out = tmp_path / "out"
    export_bench.export_all(db, out, routing_path=_routing(tmp_path))
    sft, syn, gates = (_rows(out / n) for n in ("pure_steel_sft.jsonl", "pure_steel_dpo_syntax.jsonl", "pure_steel_dpo_gates.jsonl"))
    assert sft["p0"]["weight_tags"] == {"q2_local_caged": 2.0}
    assert gates["p0"]["weight_tags"] == {"q2_local_caged": 2.0}
    assert gates["p0"]["curriculum_weight"] == 2 * gates["p1"]["curriculum_weight"]  # same layer, 2.0x
    assert "q2_local_caged" not in sft["p1"]["weight_tags"]
    assert "pure_steel_dpo_syntax.jsonl" and "p3" in syn  # syntax file still written


def test_caged_weight_is_multiplicative_and_capped() -> None:
    w = export_bench.compute_curriculum_weight("L3_VISUAL", tool_branch="b", caged_branches={"b"}, flagship=True,
                                               builder_ai_family="a", inspector_ai_family="b", source="organic")
    assert w == export_bench.MAX_CURRICULUM_WEIGHT  # 4.0 * 2 * 2 * 1.5 * 1.5 = 36 -> capped
    assert export_bench.compute_curriculum_weight("L2_GATE", flagship=True) == 2.5 * 2.0


def test_flagship_2x_and_canary_veto(tmp_path: Path) -> None:
    db = _seed(tmp_path, canary_delta=-0.005)
    out = tmp_path / "ok"
    res = export_bench.export_all(db, out, routing_path=_routing(tmp_path))
    g = _rows(out / "pure_steel_dpo_gates.jsonl")
    assert g["p2"]["weight_tags"] == {"flagship": 2.0}
    assert g["p2"]["curriculum_weight"] == 2 * g["p1"]["curriculum_weight"]
    assert res["flagship_records"] == 1 and res["flagship_boost_vetoed"] is False

    db2 = _seed(tmp_path / "v", canary_delta=-0.05) if (tmp_path / "v").mkdir() is None else None
    out2 = tmp_path / "veto"
    res2 = export_bench.export_all(db2, out2, routing_path=_routing(tmp_path))
    g2 = _rows(out2 / "pure_steel_dpo_gates.jsonl")
    assert g2["p2"]["weight_tags"] == {} and g2["p2"]["curriculum_weight"] == g2["p1"]["curriculum_weight"]
    assert res2["flagship_boost_vetoed"] is True and res2["flagship_records"] == 0


def _cf(i: int, code: str = "AABB_INTERSECTION") -> dict:
    return {"id": f"mut-{i}", "source": "counterfactual_mutator", "error_code": code, "prompt": "p",
            "chosen": "{}", "rejected": json.dumps({"i": i})}


def test_build_round2_mix_is_60_40_and_deterministic() -> None:
    real = [{"id": f"r{i}", "curriculum_weight": 1.0 + (i % 3)} for i in range(30)]
    cf = [{"id": f"c{i}", "curriculum_weight": 1.0} for i in range(100)]
    mix = export_bench.build_round2_mix(real, cf)
    n_real = sum(r["mix_source"] == "real_pure_steel" for r in mix)
    assert (n_real, len(mix) - n_real) == (30, 20) and n_real / len(mix) == 0.6
    assert mix == export_bench.build_round2_mix(real, cf)
    # counterfactual-scarce: real is trimmed (highest weight first) to keep 60/40
    mix2 = export_bench.build_round2_mix(real, cf[:6])
    assert sum(r["mix_source"] == "real_pure_steel" for r in mix2) == 9 and len(mix2) == 15
    assert export_bench.build_round2_mix(real, []) == []


def test_round2_mix_cli_weights_counterfactuals_by_miss_rate(tmp_path: Path) -> None:
    db = _seed(tmp_path, miss=0.5)  # AABB_INTERSECTION multiplier = 1.0 + 2.0 * 0.5 = 2.0
    out = tmp_path / "out"
    out.mkdir()
    (out / "pure_steel_dpo_gates.jsonl").write_text(
        "\n".join(json.dumps(_cf(i)) for i in range(4)) + "\n", encoding="utf-8")
    res = export_bench.export_all(db, out, routing_path=_routing(tmp_path), round2_mix=True)
    assert res["counterfactual_pool"] == 4
    mix = [json.loads(l) for l in (out / "pure_steel_round2_mix.jsonl").read_text(encoding="utf-8").splitlines()]
    uniq = {r["id"]: r["mix_source"] for r in mix}  # repeats carry priority; the unique split is what stays 60/40
    real = [i for i, m in uniq.items() if m == "real_pure_steel"]
    cf = [i for i, m in uniq.items() if m == "counterfactual_mutator"]
    assert len(real) + len(cf) == res["round2_mix_count"] and len(real) == 6 and len(cf) == 4  # 4 mutator pairs -> 6 real: exactly 60/40
    assert res["round2_real_share"] == 0.6
    assert all(r["curriculum_weight"] == 2.0 for r in mix if r["mix_source"] == "counterfactual_mutator")
    assert export_bench.main(["--db", str(db), "--out-dir", str(tmp_path / "o2"), "--round2-mix"]) == 0
