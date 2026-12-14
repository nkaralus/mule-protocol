"""Offline tests for eval_adapter's real-inference helpers and mock fallback (no GPU, no model load)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from mule_protocol import eval_adapter

REF = '{"action": "apply_guard", "trap_id": "t1", "tool": "x:y", "code": "H_GATE", "rule": "free text"}'


def test_valid_prefix_len_and_scoring() -> None:
    keys = list(json.loads(REF).keys())
    assert eval_adapter._valid_prefix_len(REF, keys) == len(REF)
    broken = '{"action": "apply_guard", "oops": 1}'
    assert eval_adapter._valid_prefix_len(broken, keys) < len(broken)
    row = {"chosen": REF}
    assert eval_adapter.score_text_generation(row, REF)["ok"] is True
    # different free-text value still passes (rule is not a semantic key)
    assert eval_adapter.score_text_generation(row, REF.replace("free text", "other"))["ok"] is True
    # wrong code, wrong key order, prose around the JSON, duplicate keys: all fail
    assert eval_adapter.score_text_generation(row, REF.replace("H_GATE", "H_PARAM"))["ok"] is False
    # balanced extraction tolerates leading prose; the strict-skeleton gap is still reported via valid_chars
    assert eval_adapter.score_text_generation(row, "Sure! " + REF)["ok"] is True
    assert eval_adapter.score_text_generation(row, "Sure! " + REF)["valid_chars"] < len("Sure! " + REF)
    assert eval_adapter.score_text_generation(row, '{"code": "H_GATE", "action": "apply_guard"}')["ok"] is False
    assert eval_adapter.score_text_generation(row, REF[:-1] + ', "code": "H_GATE"}')["ok"] is False
    assert eval_adapter.score_text_generation(row, "")["ok"] is False


def test_canary_containment() -> None:
    row = {"expected": "[2, 4, 6]"}
    assert eval_adapter.score_text_generation(row, "The answer is [2, 4, 6].")["ok"] is True
    assert eval_adapter.score_text_generation(row, "[2, 4]")["ok"] is False


def test_forced_chars_accounting() -> None:
    row = {"chosen": REF}
    res = eval_adapter.score_text_generation(row, '{"action": "apply_guard", "WRONG": 1}')
    assert 0 < res["valid_chars"] < res["total_chars"]


def test_run_eval_mock_fallback_and_telemetry_columns(tmp_path: Path) -> None:
    sft = tmp_path / "sft.jsonl"
    rows = [{"id": f"r{i}", "layer": "L2_GATE", "error_code": "H_GATE", "gate": "H_GATE", "chosen": REF} for i in range(4)]
    sft.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    db = tmp_path / "rag2.sqlite"
    res = eval_adapter.run_eval(
        prod_adapter="p", cand_adapter="c", holdout_path=tmp_path / "h.jsonl", sft_path=sft,
        canary_path=tmp_path / "none.jsonl", db_path=db,
        predict_fn=lambda a, r: a == "c", forced_rate_fn=lambda: 0.125, eval_mode="real",
    )
    assert res["approved"] is True and res["eval_mode"] == "real" and res["gbnf_forced_token_rate"] == 0.125
    conn = sqlite3.connect(db)
    try:
        mode, rate, layers = conn.execute(
            "SELECT eval_mode, gbnf_forced_token_rate, layer_scores_json FROM adapter_eval_telemetry"
        ).fetchone()
    finally:
        conn.close()
    assert mode == "real" and rate == 0.125 and "L2_GATE" in json.loads(layers)


def test_cli_refuses_missing_adapter_without_mock(tmp_path: Path) -> None:
    # real mode must fail loudly (exit 3), never fall back to the stub silently
    assert eval_adapter.main(["--cand", str(tmp_path / "nope"), "--db", str(tmp_path / "d.sqlite")]) == 3
    assert eval_adapter.main(["--mode", "vision", "--adapter", str(tmp_path / "nope")]) == 3


def test_neutral_spec_from_row_is_blind() -> None:
    row = {"image": "C:/x/mut-tkt-1_mutated.png", "messages": [{"role": "user", "content": '"bone_count": 7, "verdict": "REJECT"'}]}
    spec = eval_adapter._neutral_spec_from_row(row)
    assert spec["bone_count"] == 7 and "verdict" not in spec


def test_parse_vision_response_fences_aliases_and_rate():
    from mule_protocol.eval_adapter import parse_vision_response, evaluate_vision_inspector

    raw = 'Sure!\n```json\n{"Verdict": "reject", "code": "z-fight", "locus": {"entity_or_bone": " Detached Pivot "}}\n```'
    pred, ok = parse_vision_response(raw)
    assert ok and pred["verdict"] == "REJECT" and pred["code"] == "COPLANAR_Z_FIGHT"
    assert pred["locus"]["entity_or_bone"] == "detached_pivot"
    assert parse_vision_response("no json here") == ({}, False)
    assert parse_vision_response("{bad} then {\"code\": null}")[0]["code"] is None

    rows = [{"messages": [{"role": "assistant", "content": '{"verdict":"REJECT","code":"COPLANAR_Z_FIGHT","locus":{"entity_or_bone":"detached_pivot"}}'}]}]
    res = evaluate_vision_inspector(rows, holdout_ratio=1.0, predict_fn=lambda r: pred)
    assert res["defect_code_accuracy"] == 1.0 and res["entity_or_bone_accuracy"] == 1.0
    assert evaluate_vision_inspector(rows, holdout_ratio=1.0, predict_fn=lambda r: {})["defect_code_accuracy"] == 0.0


def test_extract_json_object_think_fences_and_balanced():
    from mule_protocol.eval_adapter import extract_json_object, score_text_generation

    messy = '<think>maybe {"code": "WRONG"} hmm</think>\nHere:\n```json\n{"action": "patch_rig", "op": "clamp_uv_bounds", "meta": {"n": "}"}, "code": "VIEWPORT_BOUNDS_CLIP"}\n```\ntrailing text'
    assert extract_json_object(messy)["code"] == "VIEWPORT_BOUNDS_CLIP"
    assert extract_json_object("<think>never closed {\"a\": 1}") is None
    assert extract_json_object("no braces") is None

    row = {"chosen": '{"action": "patch_rig", "op": "clamp_uv_bounds", "target": "a.geo.json", "code": "VIEWPORT_BOUNDS_CLIP"}'}
    assert score_text_generation(row, messy)["ok"] is False  # target missing -> semantic gate fails
    good = '```json\n{"code": "viewport_bounds_clip", "target": " a.geo.json ", "op": "clamp_uv_bounds", "action": "patch_rig"}\n```'
    assert score_text_generation(row, good)["ok"] is True  # reordered keys / fences / case no longer fail
    assert score_text_generation(row, '{"action": "patch_rig", "op": "x", "target": "a.geo.json", "code": "VIEWPORT_BOUNDS_CLIP"}')["ok"] is False
