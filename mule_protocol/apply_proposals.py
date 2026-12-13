"""Over-Clamp-Safe Proposal Compiler (python -m mule_protocol.apply_proposals).

Reads data/schema_tightening_proposals.json, replays every historical PURE_STEEL asset
against the proposed tightened bounds (REJECTED_OVERCONSTRAINED gate), widens bounds or
quarantines failing proposals, and writes data/active_schema_clamps.json + rag_recipes_fts.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402


def _load_pure_steel_assets(db_path: Path) -> List[Dict[str, Any]]:
    conn = ensure_rag2_db(db_path)
    assets: List[Dict[str, Any]] = []
    try:
        rows = conn.execute(
            "SELECT id, tool_name, error_code, chosen_args_json, working_json_or_code FROM pure_steel"
        ).fetchall()
        for pid, tool, ecode, ch_json, working in rows:
            for raw in (ch_json, working):
                if not raw or raw == "{}":
                    continue
                try:
                    doc = json.loads(raw)
                    if isinstance(doc, dict):
                        assets.append({"id": pid, "tool_name": tool, "error_code": ecode, "doc": doc})
                        break
                except json.JSONDecodeError:
                    continue
    finally:
        conn.close()
    return assets


def _check_asset_against_proposal(
    doc: Dict[str, Any],
    proposal: Dict[str, Any],
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Check a single historical PURE_STEEL doc against proposal's slot rules & clamps.

    Returns (ok, reason, widening_hint).
    """
    clamps = proposal.get("compile_clamps_default") or {}
    slot_rules = proposal.get("validator_slot_rules") or {}

    # 1. Check numeric ranges
    for key, rng in (clamps.get("ranges") or {}).items():
        if key in doc and isinstance(doc[key], (int, float)) and isinstance(rng, (list, tuple)) and len(rng) == 2:
            val = float(doc[key])
            lo, hi = float(rng[0]), float(rng[1])
            if val < lo or val > hi:
                return False, f"REJECTED_OVERCONSTRAINED: {key}={val} outside [{lo}, {hi}]", {
                    "kind": "range", "key": key, "val": val,
                }

    # 2. Check enum clamps
    for key, allowed in (clamps.get("enums") or {}).items():
        if key in doc and isinstance(allowed, list) and allowed:
            if str(doc[key]) not in [str(a) for a in allowed]:
                return False, f"REJECTED_OVERCONSTRAINED: {key}={doc[key]!r} not in {allowed}", {
                    "kind": "enum", "key": key, "val": str(doc[key]),
                }

    # 3. Check slot_rules (minLength, maxLength, pattern)
    for key, rule in slot_rules.items():
        if key not in doc or not isinstance(rule, dict):
            continue
        val = doc[key]
        if rule.get("type") == "string" and isinstance(val, str):
            if "minLength" in rule and len(val) < int(rule["minLength"]):
                return False, f"REJECTED_OVERCONSTRAINED: {key} len {len(val)} < {rule['minLength']}", None
            if "maxLength" in rule and len(val) > int(rule["maxLength"]):
                return False, f"REJECTED_OVERCONSTRAINED: {key} len {len(val)} > {rule['maxLength']}", None
            if "pattern" in rule and not re.fullmatch(rule["pattern"], val):
                return False, f"REJECTED_OVERCONSTRAINED: {key}={val!r} failed pattern", None

    return True, "ok", None


def apply_proposals(
    *,
    proposals_path: Optional[Path] = None,
    db_path: Path = RAG2_DB_PATH,
    out_clamps_path: Optional[Path] = None,
    extra_golden_assets: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate tightening proposals against all historical PURE_STEEL assets; widen or quarantine on regression."""
    ppath = proposals_path or (REPO_ROOT / "data" / "schema_tightening_proposals.json")
    if not ppath.is_file():
        return {"ok": True, "applied": 0, "widened": 0, "quarantined": 0, "proposals": []}

    raw_data = json.loads(ppath.read_text(encoding="utf-8"))
    proposals = list(raw_data.get("proposals") or [])
    assets = _load_pure_steel_assets(db_path)
    if extra_golden_assets:
        assets.extend(extra_golden_assets)

    approved_proposals: List[Dict[str, Any]] = []
    quarantined_proposals: List[Dict[str, Any]] = []
    widened_count = 0

    for prop in proposals:
        p = copy.deepcopy(prop)
        branch = str(p.get("tool_branch") or "")
        matching = [a for a in assets if not branch or a.get("tool_name") == branch or branch.endswith(str(a.get("tool_name")))]
        if not matching:
            matching = assets

        quarantined = False
        was_widened = False
        for asset in matching:
            ok, reason, hint = _check_asset_against_proposal(asset["doc"], p)
            if not ok:
                if hint and hint["kind"] == "range":
                    k, v = hint["key"], hint["val"]
                    rng = p.setdefault("compile_clamps_default", {}).setdefault("ranges", {})[k]
                    rng[0] = min(float(rng[0]), v)
                    rng[1] = max(float(rng[1]), v)
                    was_widened = True
                elif hint and hint["kind"] == "enum":
                    k, v = hint["key"], hint["val"]
                    enums = p.setdefault("compile_clamps_default", {}).setdefault("enums", {})[k]
                    if v not in enums:
                        enums.append(v)
                    was_widened = True
                else:
                    p["status"] = "quarantined"
                    p["quarantine_reason"] = reason
                    quarantined_proposals.append(p)
                    quarantined = True
                    break

        if not quarantined:
            if was_widened:
                p["status"] = "widened"
                widened_count += 1
            else:
                p["status"] = "approved"
            approved_proposals.append(p)

    # Write active_schema_clamps.json
    cpath = out_clamps_path or (REPO_ROOT / "data" / "active_schema_clamps.json")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    active_map = {
        f"{p['tool_branch']}:{p['error_code']}": {
            "tool_branch": p["tool_branch"],
            "error_code": p["error_code"],
            "status": p["status"],
            "validator_slot_rules": p.get("validator_slot_rules", {}),
            "compile_clamps_default": p.get("compile_clamps_default", {}),
        }
        for p in approved_proposals
    }
    cpath.write_text(
        json.dumps({"ok": True, "active": active_map, "quarantined": quarantined_proposals}, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    # Sync approved/widened proposals into rag_recipes_fts
    conn = ensure_rag2_db(db_path)
    try:
        for p in approved_proposals:
            conn.execute("DELETE FROM rag_recipes_fts WHERE error_code = ? AND gate = ?", (p["error_code"], p["tool_branch"]))
            conn.execute(
                "INSERT INTO rag_recipes_fts (error_code, gate, rule_text, fix_formula, golden_packet_json) VALUES (?, ?, ?, ?, ?)",
                (p["error_code"], p["tool_branch"], p["rule_text"], p["fix_formula"], json.dumps(p["compile_clamps_default"])),
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "ok": True,
        "applied": len(approved_proposals),
        "widened": widened_count,
        "quarantined": len(quarantined_proposals),
        "out_clamps_path": str(cpath),
        "quarantined_items": quarantined_proposals,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Apply schema tightening proposals with anti-over-clamping gate.")
    parser.add_argument("--proposals", default="")
    parser.add_argument("--db", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    res = apply_proposals(
        proposals_path=Path(args.proposals) if args.proposals else None,
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
        out_clamps_path=Path(args.out) if args.out else None,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
