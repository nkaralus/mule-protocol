from __future__ import annotations

import json
import re
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import export_bench
from mule_protocol.export_bench import (
    ROUND2_WEIGHT_CAP, counterfactual_key, normalize_round2_weights, repeat_count,
)

REPO = Path(__file__).resolve().parent.parent
SMELT = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")


def _db(tmp_path: Path) -> Path:
    db = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(db)
    conn.execute("INSERT INTO pure_steel (id, tool_name, error_code, title, root_cause_rule, chosen_args_json,"
                 " rejected_args_json, promoted_at) VALUES ('p0','t','L2_GATE_X','t','r','{\"action\":\"patch_rig\",\"op\":\"clamp_into_bounds\",\"target\":\"m.geo.json\",\"code\":\"VIEWPORT_BOUNDS_CLIP\"}','{\"b\":1}','2026-12-14')")
    conn.commit()
    conn.close()
    return db


def _cf(i: int, **extra) -> dict:
    return {"id": f"mut-{i}", "source": "counterfactual_mutator", "error_code": "AABB_INTERSECTION", "prompt": f"p{i}",
            "chosen": "{}", "rejected": f"{{\"i\":{i}}}", **extra}


def _seed_gates(out: Path, rows: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "pure_steel_dpo_gates.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _load(p: Path) -> list:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_counterfactuals_preserved_by_default_and_deduplicated(tmp_path: Path) -> None:
    db, out = _db(tmp_path), tmp_path / "out"
    # two rows share one ticket_id, a third is a prompt/chosen/rejected duplicate of the first -> dedup to 2
    rows = [_cf(1, ticket_id="T1"), _cf(2, ticket_id="T1"), _cf(3), _cf(3)]
    _seed_gates(out, rows)
    res = export_bench.export_all(db, out, routing_path=tmp_path / "none.json")
    got = _load(out / "pure_steel_dpo_gates.jsonl")
    cfs = [r for r in got if r.get("source") == "counterfactual_mutator"]
    assert len(cfs) == 2 and res["counterfactuals_preserved"] == 2
    assert any(r["id"] == "p0" for r in got)  # real gate pair still exported
    export_bench.export_all(db, out, routing_path=tmp_path / "none.json")  # idempotent across repeated runs
    assert len([r for r in _load(out / "pure_steel_dpo_gates.jsonl") if r.get("source") == "counterfactual_mutator"]) == 2


def test_reset_pool_and_no_preserve_wipe_counterfactuals(tmp_path: Path) -> None:
    db = _db(tmp_path)
    for kw in ({"reset_pool": True}, {"preserve_counterfactuals": False}):
        out = tmp_path / f"o{len(kw)}{list(kw)[0]}"
        _seed_gates(out, [_cf(1), _cf(2)])
        res = export_bench.export_all(db, out, routing_path=tmp_path / "none.json", **kw)
        assert not [r for r in _load(out / "pure_steel_dpo_gates.jsonl") if r.get("source") == "counterfactual_mutator"]
        assert res["counterfactuals_preserved"] == 0
    out = tmp_path / "cli"
    _seed_gates(out, [_cf(1)])
    assert export_bench.main(["--db", str(db), "--out-dir", str(out), "--reset-pool"]) == 0
    assert not [r for r in _load(out / "pure_steel_dpo_gates.jsonl") if r.get("source") == "counterfactual_mutator"]
    _seed_gates(out, [_cf(1)])
    assert export_bench.main(["--db", str(db), "--out-dir", str(out)]) == 0  # default keeps it
    assert len([r for r in _load(out / "pure_steel_dpo_gates.jsonl") if r.get("source") == "counterfactual_mutator"]) == 1
    assert counterfactual_key(_cf(1, ticket_id="X")) == "ticket:X"


def test_repeat_tiers() -> None:
    assert [repeat_count(w) for w in (0.5, 3.0, 3.01, 6.0, 6.01, 9.0, 9.01, 16.0)] == [1, 1, 2, 2, 3, 3, 4, 4]


def test_round2_weights_mean_one_cap_three_with_deterministic_repeats() -> None:
    mix = [{"id": f"r{i}", "mix_source": "real_pure_steel", "curriculum_weight": w}
           for i, w in enumerate([1.0] * 20 + [2.5] * 10 + [7.5] * 3 + [16.0] * 2)]
    mix += [{"id": f"c{i}", "mix_source": "counterfactual_mutator", "curriculum_weight": 1.0 + (i % 3)} for i in range(25)]
    out = normalize_round2_weights(mix)
    ws = [x["weight"] for x in out]
    assert abs(sum(ws) / len(ws) - 1.0) < 1e-4
    assert max(ws) <= ROUND2_WEIGHT_CAP + 1e-9 and min(ws) > 0
    ids = [x["id"] for x in out]
    assert ids.count("r30") == 3 and ids.count("r33") == 4 and ids.count("r0") == 1  # 7.5x -> 3 copies, 16x -> 4 copies
    assert out == normalize_round2_weights(mix)  # deterministic
    assert [x["id"] for x in out] != sorted(ids)  # shuffled, not clustered
    assert normalize_round2_weights([]) == []


def test_round2_mix_file_is_normalized_and_uniform_schema(tmp_path: Path) -> None:
    db, out = _db(tmp_path), tmp_path / "out"
    _seed_gates(out, [_cf(i, shop_ticket={"ticket_id": f"t{i}", "x": [1]}) for i in range(3)])
    res = export_bench.export_all(db, out, routing_path=tmp_path / "none.json", round2_mix=True)
    rows = _load(out / "pure_steel_round2_mix.jsonl")
    assert len(rows) == res["round2_expanded_count"] >= res["round2_mix_count"]
    assert len({tuple(sorted(r)) for r in rows}) == 1  # one schema for real + counterfactual rows
    assert abs(res["round2_mean_weight"] - 1.0) < 1e-4 and res["round2_max_weight"] <= ROUND2_WEIGHT_CAP + 1e-9
    assert {r["mix_source"] for r in rows} == {"real_pure_steel", "counterfactual_mutator"} or not rows
    # the preserved pool survived the --round2-mix rewrite of the gates file
    assert len([r for r in _load(out / "pure_steel_dpo_gates.jsonl") if r.get("source") == "counterfactual_mutator"]) == 3


def test_smelt_ps1_grad_norm_and_round2_switch() -> None:
    assert re.findall(r"max_grad_norm=([0-9.]+)", SMELT) == ["0.5", "0.5"]  # common() (SFT + both DPO) and vision SFT
    common = SMELT[SMELT.index("def common("):SMELT.index("model, tokenizer = FastLanguageModel")]
    assert "max_grad_norm=0.5" in common
    assert "**common()" in SMELT and SMELT.count("**common()") == 3  # SFT + 2 DPO configs all go through common()
    assert "[switch]$Round2" in SMELT and "-Round2 and -EvalOnly are mutually exclusive" in SMELT
    i1 = SMELT.index("& $PyExe -m mule_protocol.export_bench\n")
    i2 = SMELT.index("& $PyExe -m mule_protocol.mutate_spatial --engine bedrock --render-som --crop-to-locus")
    i3 = SMELT.index("& $PyExe -m mule_protocol.export_bench --round2-mix")
    assert i1 < i2 < i3  # canonical order: export -> mutate -> export --round2-mix
    assert "MIX if ROUND2" in SMELT and "pure_steel_round2_mix.jsonl" in SMELT
