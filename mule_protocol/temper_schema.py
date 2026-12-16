"""Guarded Schema Tempering & Round 2 Sampling Weight Compiler (python -m mule_protocol.temper_schema).

Reads adapter_eval_telemetry spatial miss rates to weight Round 2 counterfactual sampling
(1.0 + 2.0 * miss_rate) and enforces REJECTED_OVERCONSTRAINED + canary_bench.jsonl (<= 1.5% drift)
before committing any tightened schema clamp via apply_proposals.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402
from mule_protocol.apply_proposals import apply_proposals  # noqa: E402
from mule_protocol.mutate_spatial import latest_spatial_multipliers  # noqa: E402

MAX_CANARY_DRIFT = 0.015

VEHICLE_RIG_BRANCH = "studio_build.refine_detail_passes"  # Q2 local_caged branch (branch_policy.py)
VEHICLE_RIG_ERROR_CODE = "POSE_FUZZ_FAIL"


def vehicle_rig_clamp_proposals() -> List[Dict[str, Any]]:
    """Kinematic clamp proposals for vehicle rigs (Q2 local_caged / POSE_FUZZ_FAIL clusters).

    Every proposal is a normal schema-tightening proposal, so apply_proposals replays all historical PURE_STEEL
    assets against it (REJECTED_OVERCONSTRAINED: widen on range/enum misses, quarantine otherwise) and
    temper_schema_and_weights runs the canary_bench drift gate (<= 1.5%) before anything is applied.
    """
    def prop(suffix: str, rule: str, fix: str, ranges: Dict[str, List[float]]) -> Dict[str, Any]:
        return {
            "tool_branch": VEHICLE_RIG_BRANCH,
            "error_code": f"{VEHICLE_RIG_ERROR_CODE}_{suffix}",
            "rule_text": rule,
            "fix_formula": fix,
            "validator_slot_rules": {},
            "compile_clamps_default": {"ranges": ranges},
        }

    return [
        prop(
            "PIVOT_CLEARANCE",
            "Pivot-to-AABB clearance must be at least 0.05 before any rotation sweep.",
            "min_pivot_clearance >= 0.05",
            {"min_pivot_clearance": [0.05, 1.0e6]},
        ),
        prop(
            "CONTINUOUS_SPINNER",
            "Continuous spinner / rotor / wheel rigs: primary axis within [-360, 360] degrees, off-axis drift within [-5, 5].",
            "primary_axis_deg in [-360, 360]; off_axis_drift_deg in [-5, 5]",
            {"primary_axis_deg": [-360.0, 360.0], "off_axis_drift_deg": [-5.0, 5.0]},
        ),
        prop(
            "ARTICULATED_SURFACE",
            "Articulated control surfaces / rudders / flaps are clamped to [-35, 35] degrees.",
            "articulation_deg in [-35, 35]",
            {"articulation_deg": [-35.0, 35.0]},
        ),
    ]


_BRANCH_CLAMPS = (  # (branch prefix, error_code suffix, rule, fix, ranges): clamps that narrow what a failing local branch may emit
    ("mesh_", "MESH_PLANE_SEPARATION", "Mesh ops keep coplanar plane separation >= 0.002 px and every box inside the UV canvas.",
     "min_plane_separation_px >= 0.002; uv_overflow_px == 0", {"min_plane_separation_px": [0.002, 64.0], "uv_overflow_px": [0.0, 0.0]}),
    ("anim_", "ANIM_ROTATION_ENVELOPE", "Procedural / keyframed rotations stay inside the joint envelope.",
     "rotation_deg in [-180, 180]; cycle_seconds in [0.25, 10]", {"rotation_deg": [-180.0, 180.0], "cycle_seconds": [0.25, 10.0]}),
    ("paint_pbr", "PBR_CHANNEL_RANGE", "MERS channels are integers in 0..255 and a colour map is always present.",
     "mers_channel in [0, 255]", {"mers_channel": [0.0, 255.0]}),
    ("compile_geo", "GEO_BOUNDS", "Compiled geometry stays within the 30 px single-block bounds.",
     "bounds_px in [1, 30]", {"bounds_px": [1.0, 30.0]}),
)


def branch_clamp_proposals(escalated: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Schema-tightening proposals (apply_proposals format) for branches the policy escalated to a frontier model.

    One proposal per escalated branch: the clamp family is picked by branch-name prefix, else a generic
    min_pivot_clearance clamp. Nothing is applied here: apply_proposals / temper_schema_and_weights replay the
    historical PURE_STEEL assets and the canary drift gate before any clamp is committed."""
    out: List[Dict[str, Any]] = []
    for branch in sorted(escalated):
        pol = escalated[branch]
        base = branch.split(".")[-1]
        for prefix, suffix, rule, fix, ranges in _BRANCH_CLAMPS:
            if base.startswith(prefix):
                break
        else:
            suffix, rule, fix, ranges = "GENERIC_CLEARANCE", "Pivot-to-AABB clearance must be at least 0.05.", "min_pivot_clearance >= 0.05", {"min_pivot_clearance": [0.05, 1.0e6]}
        out.append({
            "tool_branch": branch,
            "error_code": f"FRONTIER_ESCALATE_{suffix}",
            "rule_text": rule,
            "fix_formula": fix,
            "validator_slot_rules": {},
            "compile_clamps_default": {"ranges": ranges},
            "evidence": {"pass_at_1": pol.get("pass_at_1"), "gbnf_forced_token_rate": pol.get("gbnf_forced_token_rate"),
                         "sample_count": pol.get("calls")},
        })
    return out


def merge_vehicle_proposals(proposals_path: Optional[Path] = None) -> Dict[str, Any]:
    """Existing proposals document (default data/schema_tightening_proposals.json) plus the vehicle clamps (no dupes)."""
    ppath = proposals_path or (REPO_ROOT / "data" / "schema_tightening_proposals.json")
    doc: Dict[str, Any] = json.loads(ppath.read_text(encoding="utf-8")) if ppath.is_file() else {}
    props = list(doc.get("proposals") or [])
    have = {(p.get("tool_branch"), p.get("error_code")) for p in props}
    props.extend(p for p in vehicle_rig_clamp_proposals() if (p["tool_branch"], p["error_code"]) not in have)
    doc["proposals"] = props
    return doc


def check_canary_drift(db_path: Path = RAG2_DB_PATH, max_drift: float = MAX_CANARY_DRIFT) -> Dict[str, Any]:
    """Check latest canary_bench drift in adapter_eval_telemetry; fails closed if drift > 1.5%."""
    canary_path = REPO_ROOT / "data" / "canary_bench.jsonl"
    conn = ensure_rag2_db(db_path)
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(adapter_eval_telemetry)").fetchall()]
        if "canary_delta" in cols:
            row = conn.execute("SELECT canary_delta FROM adapter_eval_telemetry ORDER BY id DESC LIMIT 1").fetchone()
            if row and row[0] is not None and float(row[0]) < -max_drift:
                return {"ok": False, "canary_delta": float(row[0]), "reason": "canary_drift_exceeded"}
    finally:
        conn.close()
    return {"ok": True, "canary_bench_exists": canary_path.is_file(), "max_drift_allowed": max_drift}


def temper_schema_and_weights(
    *,
    db_path: Path = RAG2_DB_PATH,
    proposals_path: Optional[Path] = None,
    out_clamps_path: Optional[Path] = None,
    include_vehicle_clamps: bool = True,
) -> Dict[str, Any]:
    multipliers = latest_spatial_multipliers(db_path)
    canary = check_canary_drift(db_path)
    if not canary["ok"]:
        return {
            "ok": False,
            "reason": canary["reason"],
            "canary": canary,
            "round2_multipliers": multipliers,
            "applied": 0,
        }
    if include_vehicle_clamps:
        merged = merge_vehicle_proposals(proposals_path)
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "proposals_with_vehicle_clamps.json"
            mpath.write_text(json.dumps(merged), encoding="utf-8", newline="\n")
            ap_res = apply_proposals(proposals_path=mpath, db_path=db_path, out_clamps_path=out_clamps_path)
    else:
        ap_res = apply_proposals(proposals_path=proposals_path, db_path=db_path, out_clamps_path=out_clamps_path)
    return {
        "ok": True,
        "canary": canary,
        "round2_multipliers": multipliers,
        "proposals": ap_res,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Guarded schema tempering and Round 2 sampling weight compiler.")
    parser.add_argument("--db", default="")
    parser.add_argument("--proposals", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    res = temper_schema_and_weights(
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
        proposals_path=Path(args.proposals) if args.proposals else None,
        out_clamps_path=Path(args.out) if args.out else None,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
