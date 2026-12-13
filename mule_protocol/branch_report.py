"""Branch-Level AI Benchmarking & Self-Tightening Schema Jig Reporter (python -m mule_protocol.branch_report)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402

MODEL_TIERS = ("3B", "9B", "14B", "frontier")
TRACKED_BRANCHES = (
    "studio_build.generate_concept",
    "studio_build.compile_geo",
    "studio_build.refine_detail_passes",
    "studio_build.paint_pbr",
    "model_validate",
    "render_rig_views",
    "visual_gate_check",
    "export_model",
    "package_pack",
)


def record_branch_event(
    *,
    tool_branch: str,
    ai_family: str = "",
    model_tier: str = "frontier",
    rung: int = 0,
    pass_at_1: float = 1.0,
    retry_count: int = 0,
    latency_ms: float = 0.0,
    error_code: str = "",
    session_id: str = "",
    db_path: Path = RAG2_DB_PATH,
) -> None:
    conn = ensure_rag2_db(db_path)
    try:
        conn.execute(
            """INSERT INTO branch_telemetry
               (timestamp, session_id, tool_branch, ai_family, model_tier, rung,
                pass_at_1, retry_count, latency_ms, error_code)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                session_id,
                tool_branch,
                ai_family,
                model_tier,
                int(rung),
                float(pass_at_1),
                int(retry_count),
                float(latency_ms),
                str(error_code or ""),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def branch_scorecard(db_path: Path = RAG2_DB_PATH, *, min_cluster_failures: int = 3) -> Dict[str, Any]:
    """Rank every branch by Pass@1 across 3B, 9B, 14B, and frontier tiers, and flag >= 3 failure clusters."""
    conn = ensure_rag2_db(db_path)
    try:
        rows = conn.execute(
            """SELECT tool_branch, model_tier, COUNT(*), AVG(pass_at_1), AVG(retry_count), AVG(latency_ms)
               FROM branch_telemetry
               GROUP BY tool_branch, model_tier"""
        ).fetchall()
        fail_rows = conn.execute(
            """SELECT tool_branch, error_code, COUNT(*) as cnt
               FROM branch_telemetry
               WHERE error_code != '' AND pass_at_1 < 1.0
               GROUP BY tool_branch, error_code
               HAVING cnt >= ?
               ORDER BY cnt DESC""",
            (int(min_cluster_failures),),
        ).fetchall()
    finally:
        conn.close()

    by_branch: Dict[str, Dict[str, Any]] = {}
    for branch, tier, cnt, avg_p1, avg_ret, avg_lat in rows:
        b = by_branch.setdefault(branch, {"tool_branch": branch, "tiers": {}, "total_calls": 0, "_weighted_p1": 0.0})
        b["tiers"][tier] = {
            "calls": int(cnt),
            "pass_at_1": round(float(avg_p1 or 0.0), 4),
            "avg_retries": round(float(avg_ret or 0.0), 2),
            "avg_latency_ms": round(float(avg_lat or 0.0), 2),
        }
        b["total_calls"] += int(cnt)
        b["_weighted_p1"] += float(avg_p1 or 0.0) * int(cnt)

    ranked: List[Dict[str, Any]] = []
    for b in by_branch.values():
        tot = b["total_calls"] or 1
        ranked.append({
            "tool_branch": b["tool_branch"],
            "overall_pass_at_1": round(b["_weighted_p1"] / tot, 4),
            "total_calls": b["total_calls"],
            "tiers": b["tiers"],
        })
    ranked.sort(key=lambda x: x["overall_pass_at_1"], reverse=True)

    tightening = [
        {"tool_branch": r[0], "error_code": r[1], "failures": int(r[2]), "action": "tighten_schema_clamps"}
        for r in fail_rows
    ]
    return {
        "ok": True,
        "branches": ranked,
        "tightening_candidates": tightening,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Branch-Level AI Benchmarking Scorecard.")
    parser.add_argument("--db", default="")
    args = parser.parse_args(argv)
    res = branch_scorecard(db_path=Path(args.db) if args.db else RAG2_DB_PATH)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
