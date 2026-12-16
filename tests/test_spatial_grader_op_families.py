"""Spatial patch grading: equivalent ops across the ticket.py and export_bench vocabularies grade the same (CPU only)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mule_protocol import eval_adapter as E
from mule_protocol.ticket import UNIFIED_SPATIAL_CODES

ROOT = Path(__file__).resolve().parent.parent


def _row(ref: dict) -> dict:
    return {"id": "t", "layer": "L2_GATE", "prompt_schema": "mule.shop_ticket/v1", "chosen": json.dumps(ref)}


def _ok(ref: dict, got: dict) -> bool:
    return bool(E.score_text_generation(_row(ref), json.dumps(got))["ok"])


# (reference as in the holdout / ticket.py, canonical export_bench-style answer for the same fault)
EQUIVALENT = [
    ({"action": "patch_rig", "op": "clamp_uv_bounds", "target": "m", "code": "VIEWPORT_BOUNDS_CLIP", "uv": [0, 0]},
     {"action": "patch_rig", "op": "clamp_into_bounds", "target": "m", "code": "VIEWPORT_BOUNDS_CLIP"}),
    ({"action": "patch_rig", "op": "snap_to_parent", "target": "w", "code": "DETACHED_HIERARCHY", "origin": [0, 0, 0]},
     {"action": "patch_rig", "op": "reattach_bone", "target": "w", "code": "DETACHED_HIERARCHY"}),
    ({"action": "patch_rig", "op": "reparent_bone", "target": "w", "parent": "root", "code": "HIERARCHY_CYCLE_OR_ORPHAN"},
     {"action": "patch_rig", "op": "reattach_bone", "target": "w", "code": "DETACHED_HIERARCHY"}),
    ({"action": "patch_rig", "op": "reattach_bone", "target": "w", "code": "DETACHED_HIERARCHY"},
     {"action": "patch_rig", "op": "reparent_bone", "target": "w", "code": "HIERARCHY_CYCLE_OR_ORPHAN"}),
    ({"action": "patch_rig", "op": "clamp_uv_bounds", "target": "m", "code": "SCALE_BOUND_FAIL"},
     {"action": "patch_rig", "op": "clamp_into_bounds", "target": "m", "code": "VIEWPORT_BOUNDS_CLIP"}),
]


@pytest.mark.parametrize("ref,got", EQUIVALENT)
def test_equivalent_spatial_ops_grade_as_pass(ref, got):
    assert _ok(ref, got)


def test_op_family_does_not_cross_fault_codes():
    clamp = {"action": "patch_rig", "op": "clamp_into_bounds", "target": "m", "code": "VIEWPORT_BOUNDS_CLIP"}
    detach = {"action": "patch_rig", "op": "reattach_bone", "target": "m", "code": "DETACHED_HIERARCHY"}
    translate = {"action": "patch_rig", "op": "translate", "target": "m", "code": "AABB_INTERSECTION"}
    assert not _ok(clamp, detach) and not _ok(detach, clamp)
    assert not _ok(translate, clamp)
    # right op name, wrong fault code: still a miss
    assert not _ok(clamp, dict(clamp, code="DETACHED_HIERARCHY"))
    # an op from another family under the right code: still a miss
    assert not _ok(detach, dict(detach, op="clamp_into_bounds"))


def test_wrong_target_is_still_a_miss():
    ref = {"action": "patch_rig", "op": "snap_to_parent", "target": "wing", "code": "DETACHED_HIERARCHY"}
    assert not _ok(ref, dict(ref, op="reattach_bone", target="tail"))


def test_families_cover_every_unified_spatial_code_and_ops_are_disjoint_by_code():
    assert set(E.SPATIAL_PATCH_OP_FAMILIES) == set(UNIFIED_SPATIAL_CODES)
    seen = {}
    for code, ops in E.SPATIAL_PATCH_OP_FAMILIES.items():
        for op in ops:
            if op == "translate":  # shared by the coplanar and AABB families, disambiguated by the fault code
                continue
            assert seen.setdefault(op, code) == code


def _adapter(d: Path) -> Path:
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"x")
    return d


def test_prod_baseline_resolution_without_bootstrap(tmp_path):
    live = _adapter(tmp_path / "qwen-forge-v1")
    prev = _adapter(tmp_path / "qwen-forge-v1-prev")
    rej = _adapter(tmp_path / "qwen-forge-v1-rejected-1")
    reg = tmp_path / "active_models.json"
    reg.write_text(json.dumps({"qwen": {"adapter": str(live), "promoted": True}}), encoding="utf-8")
    assert E.resolve_prod_adapter("", str(live), reg) == str(prev)            # -prev snapshot wins
    assert E.resolve_prod_adapter("", str(rej), reg) == str(live)             # no snapshot: the promoted registry ancestor
    reg.write_text(json.dumps({"qwen": {"adapter": str(live), "promoted": False}}), encoding="utf-8")
    assert E.resolve_prod_adapter("", str(rej), reg) == E.BASE_MODEL_LABEL    # unpromoted ancestor is never a baseline
    assert E.resolve_prod_adapter("", str(live), reg) == E.BASE_MODEL_LABEL
    assert E.resolve_prod_adapter("", str(_adapter(tmp_path / "other-v1")), tmp_path / "missing.json") == E.BASE_MODEL_LABEL


def test_holdout_references_all_grade_pass_against_themselves():
    rows = [json.loads(l) for l in (ROOT / "data" / "eval_holdout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    spatial = [r for r in rows if E._holdout_spatial_code(r) in UNIFIED_SPATIAL_CODES]
    assert len(spatial) >= 32
    for r in spatial:
        assert E.score_text_generation(r, r["chosen"])["ok"], r["id"]
