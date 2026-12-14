"""Round 4 RLVR scorer tiers (0.0 / 0.25 / 0.50 / 0.75 / 1.0) and the -SkipStageB switch."""
from __future__ import annotations

import json
import re
from pathlib import Path

from mule_protocol import mutate_spatial, reward_rlvr as rw
from tests.test_mutate_spatial_and_telemetry import _golden_entity_geo

REPO = Path(__file__).resolve().parent.parent


def _faulty():
    pat, tag, m = next(x for x in mutate_spatial.inject_coplanar_z_fight(_golden_entity_geo(), bone_a=0, bone_b=1) if x[1].startswith("coplanar_shimmer_z"))
    return m


TICKET = {"schema": "mule.shop_ticket/v1", "fault": {"code": "COPLANAR_Z_FIGHT", "message": "z"},
          "locus": {"entity_or_bone": "head", "target_file": "d.geo.json"}}
GOOD = {"action": "patch_rig", "op": "offset_coplanar_face", "target": "head", "code": "COPLANAR_Z_FIGHT", "delta": [0.0, 0.0, 0.05]}
WRONG_PATCH = {**GOOD, "delta": [0.0, 0.0, 0.0001]}   # still < 0.001 apart: fault survives
J = lambda o: json.dumps(o)  # noqa: E731


def test_reward_tiers() -> None:
    model = _faulty()
    assert rw.spatial_findings(model) >= {"COPLANAR_Z_FIGHT"}
    assert rw.reward("I cannot help with that.", TICKET, model) == 0.0
    assert rw.reward(J({"foo": 1}), TICKET, model) == 0.25                       # bare JSON, no remediation schema
    assert rw.reward(J(WRONG_PATCH), TICKET, model) == 0.5                       # bare + schema, fault not fixed
    assert rw.reward(J({**GOOD, "code": "H_PARAM"}), TICKET, model) == 0.5       # verified tier needs the ticket's code
    assert rw.reward("```json\n" + J({**GOOD, "code": "H_PARAM"}) + "\n```", TICKET, model) == 0.25  # schema only
    assert rw.reward("<think>fix</think>" + J(GOOD), TICKET, model) == 0.75      # schema + verified, not bare
    assert rw.reward(J(GOOD), TICKET, model) == 1.0
    assert rw.reward(J(GOOD)) == 0.5                                            # no ticket / rig: nothing to verify against


def test_breakdown_flags_and_bounds() -> None:
    b = rw.reward_breakdown(J(GOOD), TICKET, _faulty())
    assert b == {"reward": 1.0, "bare_json": True, "schema": True, "verified": True}
    assert rw.reward_breakdown('{"action": "patch_rig", "action": "patch_rig"}')["bare_json"] is False  # duplicate keys
    for t in ("", None, 5, "{", "[]"):
        assert rw.reward(t) == 0.0  # type: ignore[arg-type]


def test_verification_rejects_patches_that_introduce_new_faults() -> None:
    model = _faulty()
    far = {**GOOD, "delta": [0.0, 30.0, 0.0]}  # clears the z-fight but flings the head off the body
    assert "DETACHED_HIERARCHY" in rw.spatial_findings(rw.apply_patch(model, far))
    assert rw.reward(J(far), TICKET, model) == 0.5
    assert rw.apply_patch(model, {**GOOD, "target": "ghost_bone"}) is None
    assert rw.reward(J({**GOOD, "target": "ghost_bone"}), TICKET, model) == 0.5


def test_apply_guard_and_computed_patch_paths() -> None:
    guard_t = {"fault": {"code": "H_PARAM"}, "tool_name": "studio_build.generate_concept", "locus": {}}
    guard = {"action": "apply_guard", "tool": "studio_build.generate_concept", "code": "H_PARAM", "rule": "Avoid the trap"}
    assert rw.reward(J(guard), guard_t) == 1.0
    assert rw.reward(J({**guard, "tool": "other"}), guard_t) == 0.5
    # no rig supplied: patch_rig must equal the deterministic computed patch of the ticket
    uv_t = {"fault": {"code": "UV_BLEED_OVERLAP"}, "locus": {"entity_or_bone": "head", "target_file": "d.geo.json"}}
    uv = {"action": "patch_rig", "op": "pack_uv_islands", "target": "head", "code": "UV_BLEED_OVERLAP", "margin_px": 1}
    assert rw.reward(J(uv), uv_t) == 1.0
    assert rw.reward(J({**uv, "op": "something_else"}), uv_t) == 0.5


def test_spatial_inspectors_individually() -> None:
    clean = _golden_entity_geo()
    assert rw.spatial_findings(clean) == set()
    aabb = _golden_entity_geo()
    aabb["minecraft:geometry"][0]["bones"][1]["cubes"][0]["origin"] = [-4, 10, -2]
    assert rw.inspect_aabb_intersection(aabb)["code"] == "AABB_INTERSECTION"
    uv = _golden_entity_geo()
    uv["minecraft:geometry"][0]["bones"][0]["cubes"][0]["uv"] = [80, 80]
    assert rw.inspect_viewport_bounds_clip(uv)["code"] == "VIEWPORT_BOUNDS_CLIP"
    det = _golden_entity_geo()
    det["minecraft:geometry"][0]["bones"][1]["cubes"][0]["origin"] = [-4, 40, -4]
    assert rw.inspect_detached_hierarchy(det)["reason"] == "floating"
    det["minecraft:geometry"][0]["bones"][1]["parent"] = "nope"
    assert rw.inspect_detached_hierarchy(det)["reason"] == "missing_parent"
    assert rw.inspect_coplanar_z_fight(_faulty())["code"] == "COPLANAR_Z_FIGHT"


def test_verifiable_reward_matches_trl_shape() -> None:
    out = rw.verifiable_reward(
        [J(GOOD), [{"role": "assistant", "content": J(WRONG_PATCH)}], "nope"],
        ticket=[TICKET, json.dumps(TICKET), TICKET], model=[_faulty(), json.dumps(_faulty()), _faulty()], prompts=["p"] * 3)
    assert out == [1.0, 0.5, 0.0]
    assert rw.verifiable_reward([J(GOOD)]) == [0.5]


def test_smelt_skipstageb_switch_is_declared_and_guards_stage_b() -> None:
    text = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")
    param = text[text.index("param("):text.index(")\n", text.index("param("))]
    assert "[switch]$SkipStageB" in param
    assert 'if ($SkipStageB) { Write-Host "[Stage B] skipped (-SkipStageB)."' in text       # Stage B training + eval skipped
    assert "(-not $SkipStageB) -and ($stageBApproved -or $ForceExportGguf)" in text         # EvalOnly: no Gemma GGUF export
    assert "-and -not $SkipStageB" in text                                                 # train path: no Gemma GGUF export
    assert 'if (-not $SkipStageB) { Save-PrevSnapshot "gemma_inspector"' in text            # promoted Gemma adapter left untouched
