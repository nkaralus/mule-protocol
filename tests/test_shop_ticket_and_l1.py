"""Tests for mule.shop_ticket/v1, L1_SYNTAX MuleValidator tickets, and Scrapyard emission."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule.validator import MuleValidator
from mule_protocol import smelt, ticket


def test_mule_validator_emits_l1_syntax_shop_ticket() -> None:
    mv = MuleValidator()
    ok, block, errs, tkt = mv.validate_raw_ticket('{"frame_id":"bad"}')
    assert not ok
    assert block == {}
    assert errs
    assert tkt is not None
    assert tkt["schema"] == "mule.shop_ticket/v1"
    assert tkt["fault"]["layer"] == "L1_SYNTAX"
    assert tkt["fault"]["code"] == "L1_SLOT_SYNTAX"


def test_emit_shop_ticket_attaches_top3_recipes_and_scrapyard_grouping(tmp_path: Path) -> None:
    db_path = tmp_path / "rag2.sqlite"
    sdir = tmp_path / "trajectories"
    conn = ensure_rag2_db(db_path)
    for i in range(4):
        conn.execute(
            "INSERT INTO rag_recipes_fts VALUES (?, ?, ?, ?, ?)",
            (f"Z_FIGHTING_{i}", "BATTERY_A", f"Avoid coplanar z_fighting delta < 0.001 ({i})", "Offset by 0.01 px", "{}"),
        )
    conn.commit()
    conn.close()

    tkt = ticket.emit_shop_ticket(
        layer="L3_VISUAL",
        gate="BATTERY_A",
        code="Z_FIGHTING",
        message="Coplanar z-fighting 0.0005 px on x",
        entity_or_bone="wing_left",
        measured={"delta_px": 0.0005},
        expected_bound=">= 0.001 px",
        ai_family="issue_hunter",
        session_id="hunt-1",
        repo_path="demo_dragon",
        scrapyard_dir=sdir,
        db_path=db_path,
    )
    d = tkt.to_dict()
    assert d["schema"] == "mule.shop_ticket/v1"
    assert d["fault"]["layer"] == "L3_VISUAL"
    assert d["locus"]["entity_or_bone"] == "wing_left"
    assert len(d["remediation"]["top_rag_recipes"]) <= 3

    unfixed = ticket.query_unfixed_issue_hunter_tickets(db_path=db_path, limit=5)
    assert len(unfixed) == 1
    assert unfixed[0]["error_code"] == "Z_FIGHTING"
    assert unfixed[0]["shop_ticket"]["locus"]["entity_or_bone"] == "wing_left"

    # Verify scrapyard JSONL was written with locus=wing_left:Z_FIGHTING
    files = list(sdir.glob("scrapyard_*.jsonl"))
    assert len(files) == 1
    row = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
    assert row["diff_summary"] == "locus=wing_left:Z_FIGHTING"
    assert row["outcome"] == "TRAP"

    res = smelt.smelt_all(scrapyard_dir=sdir, usage_log_path=tmp_path / "none.jsonl", db_path=db_path)
    assert res["ok"] is True
