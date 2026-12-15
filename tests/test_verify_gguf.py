"""verify_gguf comparison logic (no models, no GPU)."""
from __future__ import annotations

import json

from mule_protocol import verify_gguf as VG

REF = {"action": "patch_rig", "op": "clamp_uv_bounds", "target": "a.geo.json", "code": "VIEWPORT_BOUNDS_CLIP", "uv": [0, 0], "bounds": [64, 64]}


def _row(i):
    return {"id": f"r{i}", "layer": "L2_GATE", "error_code": "SCALE_BOUND_FAIL", "gate": "SCALE_BOUND_FAIL", "chosen": json.dumps(REF)}


def test_text_parity_counts_alias_as_match_and_flags_a_real_drop():
    hold = [_row(i) for i in range(4)]
    good = json.dumps({**REF, "code": "SCALE_BOUND_FAIL"})
    bad = json.dumps({**REF, "op": "scale"})
    same = VG.compare_text(hold, [], lambda r: good, lambda r: json.dumps(REF))
    assert same["hf_overall"] == same["gguf_overall"] == 1.0 and same["parity"] and same["row_agreement"] == 1.0
    assert same["text_identical"] == 0.0  # different strings, same graded verdict
    drop = VG.compare_text(hold, [], lambda r: good, lambda r: bad)
    assert drop["delta"] == -1.0 and not drop["parity"] and drop["tolerance"] == 0.1
    one = VG.compare_text(hold, [], lambda r: good, lambda r: bad if r is hold[0] else good)
    assert one["delta"] == -0.25 and not one["parity"]  # tolerance is capped at 0.10 on a tiny holdout


def test_vision_parity_uses_defect_code_accuracy():
    rows = [{"messages": [{"role": "assistant", "content": json.dumps({"code": "COPLANAR_Z_FIGHT", "locus": {"entity_or_bone": "head"}})}]}] * 7
    ok = lambda r: {"code": "COPLANAR_Z_FIGHT", "locus": {"entity_or_bone": "head"}}  # noqa: E731
    bad = lambda r: {"code": "CLEAN", "locus": {"entity_or_bone": "none"}}  # noqa: E731
    assert VG.compare_vision(rows, ok, ok)["parity"]
    assert not VG.compare_vision(rows, ok, bad)["parity"]
