from __future__ import annotations

import json

from mule_protocol.mutate_spatial import _verify_mutation_gate, generate_mutations_for_geo
from mule_protocol.ticket import CROSS_FILE_REF_CODES, synthesize_patch_from_ticket


def _sample_geo() -> dict:
    return {
        "format_version": "1.12.0",
        "minecraft:geometry": [
            {
                "description": {"identifier": "geometry.test_mob", "texture_width": 64, "texture_height": 64},
                "bones": [
                    {"name": "body", "pivot": [0, 8, 0], "cubes": [{"origin": [-4, 4, -2], "size": [8, 8, 4], "uv": [0, 0]}]},
                    {"name": "head", "parent": "body", "pivot": [0, 12, 0], "cubes": [{"origin": [-3, 12, -3], "size": [6, 6, 6], "uv": [0, 16]}]},
                ],
            }
        ],
    }


def test_cross_file_ref_codes_and_patchers() -> None:
    expected = {
        "DANGLING_RESOURCE_REF": "bind_dangling_resource_ref",
        "BROKEN_ENTITY_BRIDGE": "align_bp_rp_entity_bridge",
        "RENDER_CONTROLLER_MISMATCH": "sync_render_controller_keys",
        "SCRIPT_OR_ITEM_REF_ORPHAN": "register_item_or_script_ref",
    }
    assert set(CROSS_FILE_REF_CODES) == set(expected.keys())
    for code, op in expected.items():
        tkt = {
            "fault": {
                "layer": "L3_VISUAL" if code in ("DANGLING_RESOURCE_REF", "RENDER_CONTROLLER_MISMATCH") else "L2_GATE",
                "gate": "BATTERY_F",
                "code": code,
                "message": f"Test {code}",
            },
            "locus": {
                "target_file": "pack_RP/entity/mob.entity.json",
                "entity_or_bone": "forge:mob",
            },
        }
        patch = synthesize_patch_from_ticket(tkt)
        assert patch is not None
        assert patch["op"] == op
        assert patch["code"] == code


def test_battery_f_counterfactual_mutations_prove_gates() -> None:
    muts = generate_mutations_for_geo(_sample_geo())
    by_code = {m["error_code"]: json.loads(m["rejected"]) for m in muts}
    for code in CROSS_FILE_REF_CODES:
        assert code in by_code, f"Missing counterfactual mutator for {code}"
        ok, reason = _verify_mutation_gate(by_code[code], code)
        assert ok, f"Gate proof failed for {code}: {reason}"
