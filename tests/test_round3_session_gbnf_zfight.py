"""Round 3: prev-adapter snapshot / base_model fallback, raw remediation pass rate, session GBNF, COPLANAR_Z_FIGHT patterns."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import eval_adapter, mutate_spatial
from mule_protocol.constrain import compile_session_gbnf, compile_session_gbnf_report, numeric_range_rule
from tests.test_mutate_spatial_and_telemetry import _golden_entity_geo

REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- 1. prev snapshot / base_model fallback
def _adapter(d: Path) -> Path:
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"x")
    return d


def _registry(path: Path, promoted: bool, adapter: Path) -> Path:
    path.write_text(json.dumps({"qwen": {"adapter": str(adapter), "promoted": promoted}}), encoding="utf-8-sig")
    return path


def test_prod_defaults_to_base_model_without_a_prev_snapshot(tmp_path: Path) -> None:
    cand = _adapter(tmp_path / "qwen-forge-v1")
    reg = _registry(tmp_path / "active.json", True, cand)
    assert eval_adapter.resolve_prod_adapter("current_prod_adapter", str(cand), reg) == "base_model"


def test_prod_uses_prev_snapshot_only_when_promoted(tmp_path: Path) -> None:
    cand = _adapter(tmp_path / "qwen-forge-v1")
    prev = _adapter(tmp_path / "qwen-forge-v1-prev")
    assert eval_adapter.resolve_prod_adapter("current_prod_adapter", str(cand), _registry(tmp_path / "a.json", True, cand)) == str(prev)
    assert eval_adapter.resolve_prod_adapter("current_prod_adapter", str(cand), _registry(tmp_path / "b.json", False, cand)) == "base_model"
    # no registry at all: the snapshot itself is the evidence (smelt only writes it for a promoted adapter)
    assert eval_adapter.resolve_prod_adapter("", str(cand), tmp_path / "missing.json") == str(prev)


def test_prod_never_equals_the_candidate(tmp_path: Path) -> None:
    cand = _adapter(tmp_path / "qwen-forge-v1")
    other = _adapter(tmp_path / "other")
    assert eval_adapter.resolve_prod_adapter(str(cand), str(cand)) == "base_model"
    assert eval_adapter.resolve_prod_adapter(str(other), str(cand)) == str(other)
    assert eval_adapter.resolve_prod_adapter("base_model", str(cand)) == "base_model"
    # a prev snapshot without weights does not count
    (tmp_path / "x-prev").mkdir()
    assert eval_adapter.resolve_prod_adapter("current_prod_adapter", str(tmp_path / "x")) == "base_model"


def test_smelt_snapshots_promoted_adapters_before_training() -> None:
    text = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")
    assert "function Save-PrevSnapshot" in text
    train = text.index("if ($TrainQLoRA) {")
    stage_a = text.index('Save-PrevSnapshot "qwen" "data/qwen-forge-v1"')
    stage_b = text.index('Save-PrevSnapshot "gemma_inspector" "data/gemma4-inspector-v1"')
    first_trainer = text.index("[Stage A] Launching")
    assert train < stage_a < first_trainer and train < stage_b < first_trainer
    assert "promoted" in text[text.index("function Save-PrevSnapshot"):stage_a] and "-prev" in text


# ---------------------------------------------------------------- 2. raw_mule_pass_rate on remediation JSON
PATCH = '{"action": "patch_rig", "op": "offset_coplanar_face", "target": "head", "code": "COPLANAR_Z_FIGHT", "offset_px": 0.005}'
GUARD = '{"action": "apply_guard", "tool": "model_validate", "code": "H_PARAM", "rule": "Avoid the trap"}'


def test_raw_remediation_pass_requires_a_bare_valid_object() -> None:
    f = eval_adapter.raw_remediation_pass
    assert f(PATCH) and f(GUARD) and f("  " + PATCH + "\n")
    assert not f("<think>hmm</think>" + PATCH)
    assert not f("```json\n" + PATCH + "\n```")
    assert not f("Sure: " + PATCH)
    assert not f(PATCH + " thanks")
    assert not f('{"action": "patch_rig", "action": "patch_rig", "op": "o", "target": "t", "code": "C"}')
    assert not f('{"action": "patch_rig", "target": "head", "code": "C"}')          # op missing
    assert not f('{"action": "apply_guard", "tool": "t", "code": "C"}')              # rule missing
    assert not f('{"action": "frobnicate", "op": "o", "target": "t", "code": "C"}')
    assert not f("") and not f(None)  # type: ignore[arg-type]


def test_score_text_generation_uses_remediation_check_for_shop_ticket_rows() -> None:
    row = {"prompt_schema": "mule.shop_ticket/v1", "chosen": PATCH}
    ok = eval_adapter.score_text_generation(row, PATCH)
    assert ok["ok"] and ok["raw_mule_ok"] is True
    fenced = eval_adapter.score_text_generation(row, "<think>x</think>\n```json\n" + PATCH + "\n```")
    assert fenced["ok"] is True  # the lenient gate still extracts the object ...
    assert fenced["raw_mule_ok"] is False  # ... but the raw output is not a bare remediation JSON
    from mule.validator import MuleValidator
    slot = {"frame_id": "0x2001", "chosen": '{"frame_id":"0x2001","op":"model_validate"}'}
    assert eval_adapter.score_text_generation(slot, "nope", MuleValidator())["raw_mule_ok"] is False  # legacy rows keep MuleValidator


# ---------------------------------------------------------------- 3. compile_session_gbnf
def _alts_to_regex(rule: str) -> "re.Pattern[str]":
    out = []
    for alt in rule.split(" | "):
        toks = re.findall(r'"[^"]*"|\[[^\]]*\]', alt)
        out.append("".join(re.escape(t[1:-1]) if t[0] == '"' else t for t in toks))
    return re.compile("^(?:" + "|".join(out) + ")$")


def test_numeric_range_rule_is_exact_on_the_step_grid() -> None:
    rx = _alts_to_regex(numeric_range_rule(0.05, 2.0, 0.005))
    for good in ("0.050", "0.055", "1.000", "2.000", "0.100"):
        assert rx.match(good), good
    for bad in ("0.045", "0.000", "2.005", "0.052", "0.05", "-0.050"):
        assert not rx.match(bad), bad
    rx = _alts_to_regex(numeric_range_rule(-35, 35, 1))
    assert rx.match("-35") and rx.match("0") and rx.match("35") and not rx.match("36") and not rx.match("-36") and not rx.match("007")
    with pytest.raises(ValueError):
        numeric_range_rule(2, 1, 1)


def _rules(grammar: str) -> dict:
    return {m.group(1): m.group(2) for m in re.finditer(r"^([a-z0-9-]+) ::= (.*)$", grammar, re.M)}


def _session(tmp_path: Path):
    geo = _golden_entity_geo()
    gpath = tmp_path / "demo_mob.geo.json"
    gpath.write_text(json.dumps(geo), encoding="utf-8")
    db = tmp_path / "bus.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE world_nodes (ip TEXT PRIMARY KEY, name TEXT, subnet TEXT)")
    conn.executemany("INSERT INTO world_nodes VALUES (?,?,?)", [("10.2.2.2", "forge", "10.2.2.0/24"), ("10.2.2.9", "eyes", "10.2.2.0/24")])
    conn.commit()
    conn.close()
    clamps = tmp_path / "schema_tightening_proposals.json"
    clamps.write_text(json.dumps({"proposals": [{"compile_clamps_default": {"ranges": {"articulation_deg": [-35.0, 35.0]}}}]}), encoding="utf-8")
    ticket = {"schema": "mule.shop_ticket/v1", "fault": {"code": "COPLANAR_Z_FIGHT", "message": "m"},
              "locus": {"target_file": "pack_RP/models/entity/demo_mob.geo.json", "entity_or_bone": "head"}}
    return ticket, gpath, db, clamps


def test_session_gbnf_pins_bones_ips_and_bounds(tmp_path: Path) -> None:
    ticket, gpath, db, clamps = _session(tmp_path)
    rep = compile_session_gbnf_report(ticket, gpath, db, clamps)
    g = rep["grammar"]
    assert g == compile_session_gbnf(ticket, gpath, db, clamps)
    assert rep["bones"] == ["body", "head"]
    rules = _rules(g)
    assert rules["bone"] == '"\\"body\\"" | "\\"head\\""'          # a hallucinated bone cannot be produced
    assert "left_arm" not in g
    assert rules["ip"] == '"\\"10.2.2.2\\"" | "\\"10.2.2.9\\""'
    assert rules["code"] == '"\\"COPLANAR_Z_FIGHT\\"" | "\\"Z_FIGHTING\\""'
    assert '"\\"pack_RP/models/entity/demo_mob.geo.json\\""' in rules["file"]
    # every referenced rule is defined
    names = set(rules) | {"root", "patch", "guard"}
    for ref in re.findall(r"(?<![\"\[\\w-])([a-z][a-z0-9-]+)(?![\"\\w-])", re.sub(r'"(?:[^"\\]|\\.)*"|\[[^\]]*\]', "", g)):
        assert ref in names, ref
    # role-scoped numeric bounds
    pivot = _alts_to_regex(rules["n-min-pivot-clearance"])
    assert pivot.match("0.050") and pivot.match("1.000") and not pivot.match("0.045")
    zfight = _alts_to_regex(rules["n-offset-px"])
    assert zfight.match("0.005") and zfight.match("0.010") and not zfight.match("0.000") and not zfight.match("0.003")
    art = _alts_to_regex(rules["n-articulation-deg"])
    assert art.match("-35") and art.match("35") and not art.match("36")
    # UV canvas [0, tex_dim - span]: head cube 8x8x8 on a 64x64 sheet -> span_u 32, span_v 16
    assert _alts_to_regex(rules["n-uv-u"]).match("32") and not _alts_to_regex(rules["n-uv-u"]).match("33")
    assert _alts_to_regex(rules["n-uv-v"]).match("48") and not _alts_to_regex(rules["n-uv-v"]).match("49")
    assert rep["ranges"]["uv_u"] == {"min": 0, "max": 32, "step": 1}


def test_session_gbnf_degrades_without_optional_inputs() -> None:
    ticket = {"fault": {"code": "H_PARAM"}, "locus": {"entity_or_bone": "wing"}}
    rep = compile_session_gbnf_report(ticket)
    assert rep["bones"] == ["wing"] and rep["node_ips"] == [] and rep["target_files"] == []
    rules = _rules(rep["grammar"])
    assert rules["bone"] == '"\\"wing\\""'
    assert "[0-9.]" in rules["ip"] and "root ::= patch | guard" in rep["grammar"]
    assert "min_pivot_clearance" in rep["grammar"]  # temper_schema vehicle clamp is always present
    assert compile_session_gbnf({}).startswith("root ::=")


def test_session_gbnf_endpoint_helper(tmp_path: Path) -> None:
    from bridge.rag2_server import session_gbnf
    ticket = {"fault": {"code": "H_PARAM"}, "locus": {"entity_or_bone": "wing"}}
    out = session_gbnf({"ticket": ticket})
    assert out["ok"] and out["bones"] == ["wing"] and out["grammar"].startswith("root ::=")
    with pytest.raises(ValueError):
        session_gbnf({})
    outside = tmp_path / "x.json"
    outside.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        session_gbnf({"ticket": ticket, "geo_json_path": str(outside)})  # outside repo / forge-2 / extra roots
    with pytest.raises(ValueError):
        session_gbnf({"ticket": ticket, "geo_json_path": str(REPO / "bridge" / "rag2_server.py")})  # wrong suffix


# ---------------------------------------------------------------- 4. COPLANAR_Z_FIGHT patterns
def test_three_coplanar_patterns_are_gate_proven_at_every_scale() -> None:
    model = _golden_entity_geo()
    assert mutate_spatial.zfight_patterns(model) == []  # abutting body/head cubes are not a z-fight
    muts = mutate_spatial.inject_coplanar_z_fight(model, bone_a=0, bone_b=1)
    assert {p for p, _, _ in muts} == {"flush", "shimmer", "centerline"}
    from bedrock_forge_2 import geometry
    for pat, tag, m in muts:
        for sc in (0.5, 1.0, 2.0):
            assert mutate_spatial.zfight_patterns(m, sc) == [{"flush": "flush", "shimmer": "near", "centerline": "centerline"}[pat]], (tag, sc)
        ok, detail = mutate_spatial._verify_mutation_gate(m, "COPLANAR_Z_FIGHT")
        assert ok, (tag, detail)
        hit = geometry.inspect_coplanar_z_fight(m)
        assert (hit is not None) == (pat == "shimmer"), tag  # forge-2's detector only sees 0 < delta < 0.001
    assert model == _golden_entity_geo()
    gold = _golden_entity_geo()["minecraft:geometry"][0]["bones"]
    for pat, tag, m in muts:
        b = m["minecraft:geometry"][0]["bones"]
        if pat == "centerline":
            a, c = b[0]["cubes"][0], b[1]["cubes"][0]
            assert a["origin"][0] + a["size"][0] == 0.0 and c["origin"][0] == 0.0  # inner faces collapse onto x = 0.0
        else:
            axis = "xyz".index(tag.split("_")[2])
            a, c = b[0]["cubes"][0], b[1]["cubes"][0]
            gap = round((c["origin"][axis] + c["size"][axis]) - (a["origin"][axis] + a["size"][axis]), 6)
            assert gap == (0.0 if pat == "flush" else 0.0002), tag
            assert b[0] == gold[0]  # only cube B moves


def test_coplanar_gate_rejects_clean_and_wide_gaps() -> None:
    model = _golden_entity_geo()
    assert mutate_spatial._verify_mutation_gate(model, "COPLANAR_Z_FIGHT")[0] is False
    wide = _golden_entity_geo()
    pat, tag, m = next(x for x in mutate_spatial.inject_coplanar_z_fight(wide, bone_a=0, bone_b=1) if x[0] == "shimmer")
    m["minecraft:geometry"][0]["bones"][1]["cubes"][0]["origin"][0] += 0.01  # 0.0102 apart: no longer coplanar
    assert not mutate_spatial._verify_mutation_gate(m, "COPLANAR_Z_FIGHT")[0] or mutate_spatial.zfight_patterns(m) != ["near"]


def test_generate_mutations_emit_all_three_patterns_with_real_bones() -> None:
    pairs = mutate_spatial.generate_mutations_for_geo(_golden_entity_geo(), target_file="d.geo.json")
    z = [p for p in pairs if p["error_code"] == "COPLANAR_Z_FIGHT"]
    tags = {p["shop_ticket"]["locus"]["measured"]["mutation"] for p in z}
    assert any("flush" in t for t in tags) and any("shimmer" in t for t in tags) and any("centerline" in t for t in tags)
    assert len({p["id"] for p in z}) == len(z)
    assert {p["target_bone"] for p in z} <= {"body", "head"}


def test_corpus_applies_3x_boost_from_coplanar_miss_rate(tmp_path: Path) -> None:
    db = tmp_path / "t.sqlite"
    conn = ensure_rag2_db(db)
    conn.execute("INSERT INTO adapter_eval_telemetry (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod,"
                 " approved, coplanar_z_fight_miss_rate, eval_mode) VALUES ('t','p','c',0,0,0,1.0,'real')")
    conn.execute("INSERT INTO pure_steel (id, tool_name, error_code, title, root_cause_rule, chosen_args_json, promoted_at)"
                 " VALUES ('g1','t','','t','r',?, 'now')", (json.dumps(_golden_entity_geo()),))
    conn.commit()
    conn.close()
    assert eval_adapter.latest_spatial_multipliers(db)["COPLANAR_Z_FIGHT"] == 3.0
    out = tmp_path / "gates.jsonl"
    mutate_spatial.mutate_bedrock_corpus(db_path=db, projects_root=tmp_path / "none", out_path=out)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    z = [r for r in rows if r["error_code"] == "COPLANAR_Z_FIGHT"]
    assert z and all(r["curriculum_weight"] == 2.55 for r in z)  # 0.85 * (1.0 + 2.0 * 1.0)
    assert all(r["curriculum_weight"] == 0.85 for r in rows if r["error_code"] == "AABB_INTERSECTION")
