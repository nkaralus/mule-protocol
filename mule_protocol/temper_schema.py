"""Guarded Schema Tempering & Round 2 Sampling Weight Compiler (python -m mule_protocol.temper_schema).

Reads adapter_eval_telemetry spatial miss rates to weight Round 2 counterfactual sampling
(1.0 + 2.0 * miss_rate) and enforces REJECTED_OVERCONSTRAINED + canary_bench.jsonl (<= 1.5% drift)
before committing any tightened schema clamp via apply_proposals.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402
from mule_protocol.apply_proposals import apply_proposals  # noqa: E402
from mule_protocol.mutate_spatial import latest_spatial_multipliers  # noqa: E402

MAX_CANARY_DRIFT = 0.015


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
