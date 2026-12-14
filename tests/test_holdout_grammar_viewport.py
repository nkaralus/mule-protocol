from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule.selftest import GOOD_RAW
from mule_protocol import eval_adapter, mutate_spatial
from mule_protocol.eval_adapter import (
    grammar_forced_tokens, latest_spatial_multipliers, pseudo_tokens, refresh_holdout, score_text_generation,
)
from tests.test_mutate_spatial_and_telemetry import _golden_entity_geo

KEYS = ["action", "op", "target", "code"]
GOOD = '{"action": "patch_rig", "op": "clamp_uv_bounds", "target": "a.geo.json", "code": "VIEWPORT_BOUNDS_CLIP"}'


def _sft_row(i: int, layer: str, code: str, chosen: str, rejected: str = "{}") -> dict:
    return {"id": f"pure-{i}", "tool_name": "t", "error_code": code, "gate": "g", "layer": layer, "chosen": chosen,
            "rejected": rejected, "qwen_chatml": "x"}


def _sft(tmp_path: Path) -> Path:
    rows = [_sft_row(i, "L2_GATE", "SCALE_BOUND_FAIL", GOOD) for i in range(12)]
    rows += [_sft_row(20 + i, "L2_GATE", "HANDLER", '{"action": "apply_guard", "trap_id": "x", "tool": "t", "code": "H"}') for i in range(12)]
    rows += [_sft_row(40 + i, "L1_SYNTAX", "H_PARAM", '{"action": "apply_guard", "trap_id": "p", "tool": "t", "code": "H_PARAM"}') for i in range(4)]
    rows += [_sft_row(50 + i, "L3_VISUAL", "UV_BLEED_OVERLAP", GOOD.replace("VIEWPORT_BOUNDS_CLIP", "UV_BLEED_OVERLAP")) for i in range(4)]
    p = tmp_path / "sft.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


# ---- refreshed holdout ------------------------------------------------------------------------------------------
def test_refresh_holdout_is_stratified_ticket_prompted_and_deterministic(tmp_path: Path) -> None:
    sft, hp = _sft(tmp_path), tmp_path / "h.jsonl"
    rows = refresh_holdout(sft, hp)
    layers = {r["layer"] for r in rows}
    assert {"L1_SYNTAX", "L2_GATE", "L3_VISUAL"} <= layers
    assert sum(1 for r in rows if eval_adapter._holdout_spatial_code(r) == "VIEWPORT_BOUNDS_CLIP") >= 3
    for r in rows:
        assert r["prompt_schema"] == "mule.shop_ticket/v1"
        user = r["qwen_chatml"].split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        tkt = json.loads(user)
        assert tkt["schema"] == "mule.shop_ticket/v1" and tkt["fault"]["code"] and "locus" in tkt
        assert eval_adapter._chatml_prompt(r).endswith("<|im_start|>assistant\n")
        assert r["chosen"] not in eval_adapter._chatml_prompt(r)  # the answer is never in the prompt
    assert [r["id"] for r in refresh_holdout(sft, hp)] == [r["id"] for r in rows]  # deterministic


def test_refresh_holdout_keeps_previous_ids_flagged_round1_clean(tmp_path: Path) -> None:
    sft, hp = _sft(tmp_path), tmp_path / "h.jsonl"
    hp.write_text(json.dumps({"id": "pure-3"}) + "\n", encoding="utf-8")
    rows = refresh_holdout(sft, hp)
    clean = {r["id"] for r in rows if r["round1_clean"]}
    assert clean == {"pure-3"}


def test_refreshed_holdout_rows_grade_against_chosen(tmp_path: Path) -> None:
    rows = refresh_holdout(_sft(tmp_path), tmp_path / "h.jsonl")
    row = rows[0]
    assert score_text_generation(row, row["chosen"])["ok"] is True  # the reference answer grades 1.0
    assert score_text_generation(row, "```json\n" + row["chosen"] + "\n```")["ok"] is True  # fences tolerated
    assert score_text_generation(row, '{"action": "nope"}')["ok"] is False


def test_cli_refresh_holdout(tmp_path: Path, capsys) -> None:
    hp = tmp_path / "h.jsonl"
    assert eval_adapter.main(["--refresh-holdout", "--sft", str(_sft(tmp_path)), "--holdout", str(hp)]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["count"] == len(hp.read_text(encoding="utf-8").splitlines()) and res["viewport_bounds_clip"] >= 3


def test_stage_b_vision_rows_do_not_mask_stage_a_miss_rates(tmp_path: Path) -> None:
    db = tmp_path / "t.sqlite"
    conn = ensure_rag2_db(db)
    base = ("INSERT INTO adapter_eval_telemetry (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod,"
            " approved, viewport_bounds_clip_miss_rate, eval_mode) VALUES ('t','p','c',0,0,0,?,?)")
    conn.execute(base, (1.0, "real"))
    conn.execute(base, (0.0, "vision_real"))  # newer, but a vision row
    conn.commit()
    conn.close()
    assert latest_spatial_multipliers(db)["VIEWPORT_BOUNDS_CLIP"] == 3.0


# ---- gbnf forced-token rate --------------------------------------------------------------------------------------
def test_forced_rate_is_zero_for_conforming_output_and_does_not_cascade() -> None:
    assert grammar_forced_tokens(pseudo_tokens(GOOD), KEYS) == (0, len(pseudo_tokens(GOOD)))
    # one wrong key name: the old skeleton-prefix ratio counted everything after it (~80%); the grammar resyncs
    bad = GOOD.replace('"op"', '"WRONG"')
    forced, total = grammar_forced_tokens(pseudo_tokens(bad), KEYS)
    assert 0 < forced <= 2 and forced / total < 0.15
    old = score_text_generation({"chosen": GOOD}, bad)
    assert (old["total_chars"] - old["valid_chars"]) / old["total_chars"] > 0.5  # legacy char metric still reported
    assert old["forced_tokens"] == forced and old["total_tokens"] == total


def test_forced_rate_counts_prose_fences_and_think_wrappers() -> None:
    wrapped = "```json\n" + GOOD + "\n```"
    f1, t1 = grammar_forced_tokens(pseudo_tokens(wrapped), KEYS)
    assert f1 >= 4 and t1 > f1  # fence + newline tokens before '{' and after '}'
    f2, _ = grammar_forced_tokens(pseudo_tokens("<think>hmm</think>" + GOOD), KEYS)
    assert f2 >= 5
    f3, _ = grammar_forced_tokens(pseudo_tokens(GOOD.replace(',', ';', 1)), KEYS)
    assert f3 >= 1
    assert grammar_forced_tokens([], KEYS) == (0, 0)


def test_forced_rate_uses_real_token_pieces_when_given() -> None:
    pieces = ['{"', 'action', '":', ' "', 'patch', '_rig', '",', ' "', 'op', '":', ' "', 'x', '",', ' "', 'target', '":',
              ' "', 'a', '",', ' "', 'code', '":', ' "', 'C', '"}']
    assert "".join(pieces) == '{"action": "patch_rig", "op": "x", "target": "a", "code": "C"}'
    assert grammar_forced_tokens(pieces, KEYS) == (0, len(pieces))
    pieces[8] = "ob"  # a wrong key token
    assert grammar_forced_tokens(pieces, KEYS)[0] == 1
    assert score_text_generation({"chosen": GOOD}, "".join(pieces), pieces=pieces)["total_tokens"] == len(pieces)


def test_raw_mule_fields_unchanged_by_token_accounting() -> None:
    assert score_text_generation({"chosen": GOOD_RAW}, GOOD_RAW)["forced_tokens"] == 0


# ---- VIEWPORT_BOUNDS_CLIP counterfactuals ------------------------------------------------------------------------
def test_inject_viewport_bounds_clip_subtype_a_and_b() -> None:
    model = _golden_entity_geo()
    muts = mutate_spatial.inject_viewport_bounds_clip(model)
    a = [m for m in muts if m[0] == "A"]
    b = [m for m in muts if m[0] == "B"]
    assert a and b and {t for _, t, _ in b} >= {"render_box_x_1.0x", "render_box_x_2.0x", "render_box_y_2.0x", "render_box_z_1.0x"}
    for _, tag, m in a:
        cube = m["minecraft:geometry"][0]["bones"][0]["cubes"][0]
        size = cube["size"]
        assert cube["uv"][0] + size[0] > 64 or cube["uv"][1] + size[2] > 64, tag  # canvas overflow on u or v
    for _, tag, m in b:
        assert m["minecraft:geometry"][0]["bones"][0]["cubes"][0]["origin"] != model["minecraft:geometry"][0]["bones"][0]["cubes"][0]["origin"]
    assert model == _golden_entity_geo()  # the golden model is never mutated in place
    no_vb = _golden_entity_geo()
    for k in ("visible_bounds_width", "visible_bounds_height", "visible_bounds_offset"):
        del no_vb["minecraft:geometry"][0]["description"][k]
    assert {s for s, _, _ in mutate_spatial.inject_viewport_bounds_clip(no_vb)} == {"A"}  # B needs a render box
    assert mutate_spatial.inject_viewport_bounds_clip({}) == []


def test_viewport_counterfactuals_are_gate_proven_with_3x_boost() -> None:
    mults = {"AABB_INTERSECTION": 1.0, "COPLANAR_Z_FIGHT": 1.0, "VIEWPORT_BOUNDS_CLIP": 3.0, "DETACHED_HIERARCHY": 1.0}
    pairs = mutate_spatial.generate_mutations_for_geo(_golden_entity_geo(), target_file="d.geo.json", spatial_multipliers=mults)
    vp = [p for p in pairs if p["error_code"] == "VIEWPORT_BOUNDS_CLIP"]
    tags = {p["shop_ticket"]["locus"]["measured"]["mutation"] for p in vp}
    assert any(t.startswith("uv_") for t in tags) and any(t.startswith("render_box_") for t in tags)
    assert any("2.0x" in t for t in tags) and any("1.0x" in t for t in tags)
    assert all(p["curriculum_weight"] == round(0.85 * 3.0, 4) for p in vp)
    assert all(p["source"] == "counterfactual_mutator" for p in vp)
    # Subtype B is proven by geometry.inspect_viewport_bounds_clip, not just by geometry.validate
    detail = " ".join(str(p["shop_ticket"]["locus"]["measured"]["detail"]) for p in vp)
    assert "RENDER_BOX_SCALE_CLIP" in detail and "leaves the 64x64 texture" in detail


def test_corpus_reads_viewport_miss_rate_from_telemetry(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "t.sqlite"
    conn = ensure_rag2_db(db)
    conn.execute("INSERT INTO adapter_eval_telemetry (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod,"
                 " approved, viewport_bounds_clip_miss_rate, eval_mode) VALUES ('t','p','c',0,0,0,1.0,'real')")
    conn.execute("INSERT INTO adapter_eval_telemetry (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod,"
                 " approved, eval_mode) VALUES ('t2','p','c',0,0,0,'vision_real')")
    conn.execute("INSERT INTO pure_steel (id, tool_name, error_code, title, root_cause_rule, chosen_args_json, promoted_at)"
                 " VALUES ('g1','t','','t','r',?, 'now')", (json.dumps(_golden_entity_geo()),))
    conn.commit()
    conn.close()
    out = tmp_path / "gates.jsonl"
    res = mutate_spatial.mutate_bedrock_corpus(db_path=db, projects_root=tmp_path / "none", out_path=out)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    vp = [r for r in rows if r["error_code"] == "VIEWPORT_BOUNDS_CLIP"]
    assert res["mutations_generated"] > 0 and vp and all(r["curriculum_weight"] == 2.55 for r in vp)
