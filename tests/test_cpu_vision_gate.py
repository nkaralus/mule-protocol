from __future__ import annotations

import pytest

from mule_protocol.cpu_vision_gate import CANONICAL_CODES, gate_verdict


def _res(code: str, **kw):
    base = {"defect_code": code, "codes": [code], "needs_vision_review": False, "reasons": [] if code == "CLEAN" else ["why"]}
    base.update(kw)
    return base


@pytest.mark.parametrize("code", [c for c in CANONICAL_CODES if c != "CLEAN"])
def test_each_defect_label_is_a_deterministic_reject_without_a_gpu_call(code):
    v = gate_verdict(_res(code, codes=[code, "AABB_INTERSECTION"] if code != "AABB_INTERSECTION" else [code]))
    assert (v["route"], v["source"], v["gpu_call"]) == ("deterministic_cpu", "deterministic_cpu", False)
    assert v["verdict"] == "REJECT" and v["code"] == code and v["locus"]["entity_or_bone"] == "unspecified"
    assert v["reasons"] == ["why"] and v["codes"][0] == code  # the full code list is preserved, primary first


def test_clean_is_an_approve_with_locus_none():
    v = gate_verdict(_res("CLEAN"))
    assert v["verdict"] == "APPROVE" and v["code"] == "CLEAN" and v["locus"] == {"entity_or_bone": "none"}
    assert v["route"] == "deterministic_cpu" and v["gpu_call"] is False


def test_needs_vision_review_escalates_and_keeps_the_deterministic_context():
    v = gate_verdict(_res("CLEAN", needs_vision_review=True, reasons=["rotated cubes"]))
    assert v["route"] == "vision_model" and v["source"] == "escalated_to_vision" and v["gpu_call"] is True
    assert v["verdict"] is None and v["code"] is None
    assert v["deterministic"] == {"defect_code": "CLEAN", "codes": ["CLEAN"], "reasons": ["rotated cubes"]}


def test_code_outside_the_canonical_enum_escalates_instead_of_inventing_a_label():
    v = gate_verdict(_res("UV_BLEED_OVERLAP"))
    assert v["route"] == "vision_model" and "UV_BLEED_OVERLAP" in v["escalation_reason"]


def test_defects_key_is_accepted_as_an_alias_for_reasons():
    r = {"defect_code": "COPLANAR_Z_FIGHT", "codes": ["COPLANAR_Z_FIGHT"], "needs_vision_review": False, "defects": ["a", "b"]}
    assert gate_verdict(r)["reasons"] == ["a", "b"]


@pytest.mark.parametrize("bad", [{}, {"defect_code": "CLEAN"}, {"needs_vision_review": False}, None])
def test_malformed_results_fail_loudly(bad):
    with pytest.raises(ValueError):
        gate_verdict(bad)
