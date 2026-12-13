from __future__ import annotations

from mule_protocol.ticket import synthesize_patch_from_ticket


def test_expanded_battery_a_through_f_rung0_patch_templates() -> None:
    cases = [
        ("ORPHAN_TEMP_FILE", "unlink_orphan_temp"),
        ("Z_FIGHTING", "offset_coplanar_face"),
        ("PBR_MISSING_COLOR", "ship_color_png"),
        ("MERS_CHANNEL_OUT_OF_RANGE", "normalize_mers_channels"),
        ("UV_BLEED_OVERLAP", "pack_uv_islands"),
        ("MIRROR_INFLATE_TRAP", "clear_mirror_and_clamp_inflate"),
        ("HIERARCHY_CYCLE_OR_ORPHAN", "reparent_bone"),
        ("PIVOT_SOCKET_DETACH", "snap_pivot_to_socket"),
        ("COMPOUND_KINEMATIC_CLIP", "clamp_keyframe_rotations"),
        ("MOLANG_QUERY_OR_LINK_BROKEN", "repair_molang_and_links"),
        ("SCRIPT_OR_ITEM_REF_ORPHAN", "register_item_or_script_ref"),
        ("DANGLING_RESOURCE_REF", "bind_dangling_resource_ref"),
    ]
    for code, expected_op in cases:
        tkt = {
            "fault": {"layer": "L3_VISUAL", "gate": "issue_hunter", "code": code, "message": f"test {code}"},
            "locus": {"target_file": "pack_RP/models/entity/mob.geo.json", "entity_or_bone": "body"},
        }
        patch = synthesize_patch_from_ticket(tkt)
        assert patch is not None, f"Expected patch for {code}"
        assert patch["op"] == expected_op
        if code == "MIRROR_INFLATE_TRAP":
            assert patch.get("strip_mirror_if_inflated") is True
