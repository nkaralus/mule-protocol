from __future__ import annotations

import sqlite3
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol.ticket import synthesize_patch_from_ticket


def test_coupled_kinematic_aabb_patch_templates() -> None:
    p_piv = synthesize_patch_from_ticket({
        "fault": {"layer": "L3_VISUAL", "gate": "BATTERY_E", "code": "PIVOT_SOCKET_DETACH", "message": "detached"},
        "locus": {"target_file": "pack_RP/models/entity/mech.geo.json", "entity_or_bone": "arm", "expected_bound": {"parent_socket": [0, 8, 0]}},
    })
    assert p_piv and p_piv["coupled_aabb_check"] is True
    assert p_piv["scale_factors"] == [0.5, 1.0, 2.0]
    assert len(p_piv["pose_angles_deg"]) == 9
    assert len(p_piv["candidate_offsets"]) >= 3

    p_clip = synthesize_patch_from_ticket({
        "fault": {"layer": "L3_VISUAL", "gate": "BATTERY_E", "code": "COMPOUND_KINEMATIC_CLIP", "message": "clip"},
        "locus": {"target_file": "pack_RP/animations/mech.animation.json", "entity_or_bone": "arm"},
    })
    assert p_clip and p_clip["coupled_aabb_check"] is True
    assert p_clip["scale_factors"] == [0.5, 1.0, 2.0]
    assert len(p_clip["candidate_bounds_deg"]) >= 3


def test_rag2_store_creates_release_stamps_table(tmp_path: Path) -> None:
    dbp = tmp_path / "rag2.sqlite"
    conn = ensure_rag2_db(dbp)
    conn.close()
    c2 = sqlite3.connect(str(dbp))
    cols = [r[1] for r in c2.execute("PRAGMA table_info(release_stamps)").fetchall()]
    c2.close()
    assert "mcaddon_sha256" in cols
    assert "battery_gate_fingerprint" in cols
