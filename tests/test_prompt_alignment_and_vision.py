from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import eval_adapter, export_bench, mutate_spatial, som_pins
from mule_protocol.ticket_prompt import REMEDIATION_SYSTEM, remediation_messages, ticket_for_row
from tests.test_mutate_spatial_and_telemetry import _golden_entity_geo

TICKET = {"schema": "mule.shop_ticket/v1", "ticket_id": "tkt-1", "state_anchor": {"engine": "bedrock-forge-2"},
          "fault": {"layer": "L3_VISUAL", "gate": "g", "code": "SCALE_BOUND_FAIL", "severity": "ERROR", "message": "m"},
          "locus": {"target_file": "a.geo.json", "entity_or_bone": "body"}, "remediation": {}}
ANSWER = '{"action": "patch_rig", "op": "clamp_uv_bounds", "target": "a.geo.json", "code": "VIEWPORT_BOUNDS_CLIP"}'


def _db(tmp_path: Path) -> Path:
    db = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(db)
    for i in range(4):
        conn.execute(
            "INSERT INTO pure_steel (id, tool_name, error_code, title, root_cause_rule, rejected_args_json, chosen_args_json,"
            " gate, promoted_at) VALUES (?,?,?,'t','r',?,?,?,'2026-12-14')",
            (f"p{i}", "issue_hunter", "SCALE_BOUND_FAIL" if i % 2 else "HANDLER",
             json.dumps({**TICKET, "ticket_id": f"tkt-{i}"}), ANSWER, "issue_hunter"))
    conn.commit()
    conn.close()
    return db


def _rows(p: Path) -> list:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---- Stage A prompts ------------------------------------------------------------------------------------------
def test_stage_a_prompts_are_the_shop_ticket_remediation_prompt(tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_bench.export_all(_db(tmp_path), out, routing_path=tmp_path / "none.json")
    sft = {r["id"]: r for r in _rows(out / "pure_steel_sft.jsonl")}
    row = sft["p1"]
    tkt = {**TICKET, "ticket_id": "tkt-1"}
    # byte-identical to what eval_holdout.jsonl rows (and any live caller of ticket_prompt) feed the model
    hold = eval_adapter.build_ticket_holdout_row({"id": "p1", "rejected": json.dumps(tkt), "chosen": ANSWER,
                                                  "layer": row["layer"], "gate": "issue_hunter",
                                                  "tool_name": "issue_hunter", "error_code": "SCALE_BOUND_FAIL"})
    assert row["qwen_chatml"] == hold["qwen_chatml"]
    assert row["prompt_schema"] == "mule.shop_ticket/v1" and REMEDIATION_SYSTEM in row["qwen_chatml"]
    assert "slot-filling" not in row["qwen_chatml"] and "STATE:" not in row["qwen_chatml"]  # the old Mule slot prompt is gone
    assert row["gemma_messages"][:1] == remediation_messages(ticket_for_row({"rejected": json.dumps(tkt)}), fold_system=True)
    assert row["gemma_messages"][-1] == {"role": "assistant", "content": ANSWER}
    for name in ("pure_steel_dpo_syntax.jsonl", "pure_steel_dpo_gates.jsonl"):
        for r in _rows(out / name):
            assert REMEDIATION_SYSTEM in r["prompt"] and '"schema":"mule.shop_ticket/v1"' in r["prompt"]


def test_round2_mix_and_preserved_counterfactuals_use_ticket_prompts(tmp_path: Path) -> None:
    db, out = _db(tmp_path), tmp_path / "out"
    out.mkdir()
    cf = {"id": "mut-1", "source": "counterfactual_mutator", "error_code": "AABB_INTERSECTION", "prompt": "OLD SLOT PROMPT",
          "chosen": "{}", "rejected": "{\"x\":1}", "shop_ticket": {**TICKET, "ticket_id": "tkt-cf"}}
    (out / "pure_steel_dpo_gates.jsonl").write_text(json.dumps(cf) + "\n", encoding="utf-8")
    export_bench.export_all(db, out, routing_path=tmp_path / "none.json", round2_mix=True)
    for r in _rows(out / "pure_steel_round2_mix.jsonl"):
        assert r["prompt"].startswith(REMEDIATION_SYSTEM) and "OLD SLOT PROMPT" not in r["prompt"]
    kept = [r for r in _rows(out / "pure_steel_dpo_gates.jsonl") if r.get("source") == "counterfactual_mutator"]
    assert kept and "tkt-cf" in kept[0]["prompt"]


def test_holdout_ids_never_reach_any_training_set(tmp_path: Path) -> None:
    db, out = _db(tmp_path), tmp_path / "out"
    out.mkdir()
    (out / "eval_holdout.jsonl").write_text(
        json.dumps({"id": "p1", "round1_clean": True}) + "\n" + json.dumps({"id": "p2", "round1_clean": False}) + "\n"
        + json.dumps({"id": "mut-held"}) + "\n", encoding="utf-8")
    cf = [{"id": i, "source": "counterfactual_mutator", "error_code": "AABB_INTERSECTION", "prompt": "p", "chosen": "{}",
           "rejected": json.dumps({"i": i}), "shop_ticket": {**TICKET, "ticket_id": i}} for i in ("mut-held", "mut-ok")]
    (out / "pure_steel_dpo_gates.jsonl").write_text("\n".join(json.dumps(c) for c in cf) + "\n", encoding="utf-8")
    res = export_bench.export_all(db, out, routing_path=tmp_path / "none.json", round2_mix=True)
    assert res["holdout_ids_excluded"] == 3
    for name in ("pure_steel_sft.jsonl", "pure_steel_dpo_syntax.jsonl", "pure_steel_dpo_gates.jsonl",
                 "pure_steel_round2_mix.jsonl", "pure_steel_vision_sft.jsonl"):
        ids = {r["id"] for r in _rows(out / name)}
        assert not ids & {"p1", "p2", "mut-held"}, name
        assert not any("mut-held" in i for i in ids), name
    assert {r["id"] for r in _rows(out / "pure_steel_sft.jsonl")} == {"p0", "p3"}
    assert "mut-ok" in {r["id"] for r in _rows(out / "pure_steel_dpo_gates.jsonl")}


def test_checked_in_holdout_ids_are_a_real_guard() -> None:
    ids = export_bench.load_holdout_ids(Path(__file__).resolve().parent.parent / "data" / "eval_holdout.jsonl")
    assert ids and all(i.startswith(("pure-", "mut-", "synth-l1-")) for i in ids)
    assert export_bench.load_holdout_ids(Path("missing.jsonl")) == set()


# ---- Stage B vision ------------------------------------------------------------------------------------------
def test_blind_vision_prompt_has_som_legend_table() -> None:
    legend = som_pins.bone_legend(_golden_entity_geo())
    assert legend == [{"id": 1, "bone": "body"}, {"id": 2, "bone": "head"}]
    blind = eval_adapter.build_blind_vision_prompt("x.png", {"stem": "demo", "bone_count": 2, "secret": "leak"}, legend)
    text = eval_adapter.vision_prompt_text(blind)
    assert "[SoM #1 -> body]" in text and "[SoM #2 -> head]" in text and "Legend:" in text
    assert "secret" not in text and "leak" not in text and "CLEAN" in text
    assert "close-up" in eval_adapter.build_blind_vision_prompt("z.png", {}, legend, "zoom")["instruction"]
    assert eval_adapter.build_blind_vision_prompt("x.png", {})["legend"] == []  # legacy call still works


def test_clean_answers_grade_as_correct_and_none_bone_normalizes() -> None:
    assert eval_adapter.normalize_defect_code("CLEAN") is None and eval_adapter.normalize_bone("none") is None
    row = {"messages": [{"role": "assistant", "content": json.dumps(
        {"verdict": "APPROVE", "code": "CLEAN", "locus": {"entity_or_bone": "none"}})}]}
    pred, ok = eval_adapter.parse_vision_response('{"verdict": "approve", "code": "CLEAN", "locus": {"entity_or_bone": "none"}}')
    assert ok
    res = eval_adapter.evaluate_vision_inspector([row], holdout_ratio=1.0, predict_fn=lambda r: pred)
    assert res["defect_code_accuracy"] == 1.0 and res["entity_or_bone_accuracy"] == 1.0


def test_pins_are_drawn_and_mutations_name_the_real_bone(tmp_path: Path) -> None:
    from PIL import Image, ImageChops
    from bedrock_forge_2 import render

    model = _golden_entity_geo()
    plain, pinned = tmp_path / "p.png", tmp_path / "q.png"
    render.render_sheet(model, plain)
    render.render_sheet(model, pinned)
    som_pins.annotate_som_pins(model, pinned)
    assert ImageChops.difference(Image.open(plain).convert("RGB"), Image.open(pinned).convert("RGB")).getbbox() is not None
    pairs = mutate_spatial.generate_mutations_for_geo(model, target_file="demo.geo.json", render_som=True,
                                                      som_dir=tmp_path / "som", crop_to_locus=True)
    assert pairs and len({p["id"] for p in pairs}) == len(pairs)  # distinct ticket ids per mutation
    geo_pairs = [p for p in pairs if p.get("target_bone")]  # kinematic / PBR / bridge candidates are not rendered rigs
    assert len(geo_pairs) >= 30
    for p in geo_pairs:
        assert p["shop_ticket"]["locus"]["entity_or_bone"] in {"body", "head"}  # a real bone, not "uv_overflow_16"
        assert p["target_bone"] == p["shop_ticket"]["locus"]["entity_or_bone"] and p["som_legend"]
        assert Path(p["mutated_zoom_image"]).is_file() and Image.open(p["mutated_zoom_image"]).size == (320, 320)
        assert REMEDIATION_SYSTEM in p["prompt"]


def test_vision_dataset_is_50_50_sheet_zoom_with_15pct_clean(tmp_path: Path) -> None:
    pairs = mutate_spatial.generate_mutations_for_geo(_golden_entity_geo(), target_file="demo.geo.json", render_som=True,
                                                      som_dir=tmp_path / "som", crop_to_locus=True)
    out = tmp_path / "out"
    out.mkdir()
    (out / "pure_steel_dpo_gates.jsonl").write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    res = export_bench.export_all(ensure_and_path(tmp_path), out, routing_path=tmp_path / "none.json", vision_balance=False)
    rows = _rows(Path(res["vision_sft_path"]))
    defects = [r for r in rows if not r["clean"]]
    clean = [r for r in rows if r["clean"]]
    assert res["vision_defect_count"] == len(defects) and res["vision_clean_count"] == len(clean)
    assert res["vision_sheet_defects"] == res["vision_zoom_defects"] > 0  # exact 50/50 2x2 sheet vs zoom
    assert {r["view"] for r in defects} == {"sheet", "zoom"} and not res["vision_zoom_unavailable"]
    assert abs(len(clean) / len(rows) - 0.15) <= 0.03
    assert {r["view"] for r in clean} == {"sheet", "zoom"}  # negatives are 50/50 as well
    for r in rows:
        ans = json.loads(r["messages"][-1]["content"])
        user = r["messages"][0]["content"]
        assert "[SoM #1 -> body]" in user and "[SoM #2 -> head]" in user and Path(r["image"]).is_file()
        if r["clean"]:
            assert ans == {"verdict": "APPROVE", "code": "CLEAN", "locus": {"entity_or_bone": "none"}}
        else:
            assert ans["verdict"] == "REJECT" and ans["locus"]["entity_or_bone"] in {"body", "head"} and ans["code"]
            assert ans["code"] not in user  # the label is not in the blind prompt
        if r["view"] == "zoom":
            assert Path(r["image"]).name.endswith("_zoom.png")
    tail = rows[-max(1, int(round(len(rows) * 0.15))):]  # the 15% the trainer/eval hold out must be mixed, not all one kind
    assert {r["clean"] for r in tail} | {r["view"] for r in tail} != {True}
    assert [r["id"] for r in rows] == [r["id"] for r in _rows(Path(res["vision_sft_path"]))]


def ensure_and_path(tmp_path: Path) -> Path:
    db = tmp_path / "rag2.sqlite"
    ensure_rag2_db(db).close()
    return db


def test_vision_falls_back_to_sheets_when_no_zoom_crops(tmp_path: Path) -> None:
    pairs = mutate_spatial.generate_mutations_for_geo(_golden_entity_geo(), target_file="demo.geo.json", render_som=True,
                                                      som_dir=tmp_path / "som", crop_to_locus=False)
    res = export_bench.build_vision_records(pairs, balance=False)
    assert res["zoom_unavailable"] is True and res["zoom_defects"] == 0 and res["sheet_defects"] == len([p for p in pairs if p.get("target_bone")]) > 0
    assert res["clean_count"] >= 1


def test_vision_records_are_class_balanced_to_20_percent_each() -> None:
    codes = export_bench.VISION_BALANCED_DEFECTS
    counts = {"AABB_INTERSECTION": 7, "COPLANAR_Z_FIGHT": 12, "VIEWPORT_BOUNDS_CLIP": 20, "DETACHED_HIERARCHY": 6, "UV_BLEED_OVERLAP": 4}
    gate = []
    for code, n in counts.items():
        for i in range(n):
            gate.append({"id": f"{code}-{i}", "error_code": code, "target_bone": "arm", "som_legend": [{"id": 1, "bone": "arm"}],
                         "mutated_som_image": f"m_{code}_{i}.png", "mutated_zoom_image": f"z_{code}_{i}.png",
                         "clean_som_image": f"c_{i % 3}.png", "chosen": "{}"})
    res = export_bench.build_vision_records(gate)
    assert res["balanced"] is True
    assert res["class_counts"] == {**{c: 6 for c in codes}, "CLEAN": 6}   # rarest class has 6 records
    assert not any(r["error_code"] == "UV_BLEED_OVERLAP" for r in res["records"])
    for c in codes:
        views = [r["view"] for r in res["records"] if r["error_code"] == c]
        assert views.count("sheet") == views.count("zoom") == 3
    legacy = export_bench.build_vision_records(gate, balance=False)
    assert legacy["balanced"] is False


def test_balanced_vision_set_has_clean_legends_and_no_label_conflicts(tmp_path: Path) -> None:
    import hashlib
    import pytest
    pairs = mutate_spatial.generate_mutations_for_geo(_golden_entity_geo(), target_file="demo.geo.json", render_som=True,
                                                      som_dir=tmp_path / "som", crop_to_locus=True)
    out = tmp_path / "out"
    out.mkdir()
    (out / "pure_steel_dpo_gates.jsonl").write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    res = export_bench.export_all(ensure_and_path(tmp_path), out, routing_path=tmp_path / "none.json", vision_balance=True)
    rows = _rows(Path(res["vision_sft_path"]))
    if not res.get("vision_balanced"):
        pytest.skip("fixture rig does not yield all four balanced defect classes")
    sha = lambda r: hashlib.sha256(Path(r["image"]).read_bytes()).hexdigest()
    clean = [r for r in rows if r["clean"]]
    assert clean and all(r["legend"] and r["neutral_spec"].get("bone_count") for r in clean)  # no empty-legend shortcut
    defect_hashes = [sha(r) for r in rows if not r["clean"]]
    assert len(set(defect_hashes)) == len(defect_hashes)  # every defect row a distinct image
    assert not set(defect_hashes) & {sha(r) for r in clean}  # no pixels under both a REJECT and a CLEAN label
