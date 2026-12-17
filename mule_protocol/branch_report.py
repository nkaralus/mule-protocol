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


EXTERNAL_LAB_TIER = "external_lab"  # a model that is not the production adapter: recorded, never routed on
# model-name prefixes of the production adapters; anything else served through the gauntlet is an external lab model
PRODUCTION_MODEL_PREFIX = {"text": "qwen-forge-", "vision": "gemma4-inspector-"}


def is_production_model(model_name: str, kind: str = "text") -> bool:
    """'' (legacy / unknown caller) counts as production so old rows and callers keep their meaning."""
    name = str(model_name or "").strip().lower()
    return not name or name.startswith(PRODUCTION_MODEL_PREFIX[kind])


def one_line(text: object, limit: int = 160) -> str:
    return " ".join(str(text or "").split())[:limit]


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
    gbnf_forced_token_rate: float = 0.0,
    session_id: str = "",
    db_path: Path = RAG2_DB_PATH,
    forced_rate_source: str = "",
    model_name: str = "",
    gguf: str = "",
    fault_detail: str = "",
) -> None:
    # defence in depth: a named non-production model can never land in a routing tier, whatever the caller passed
    kind = "vision" if ai_family == "local_gemma" else "text"
    if model_name and model_tier != "frontier_reference" and not is_production_model(model_name, kind):
        model_tier = EXTERNAL_LAB_TIER
        if ai_family in ("local_qwen", "local_gemma"):
            ai_family = EXTERNAL_LAB_TIER
    conn = ensure_rag2_db(db_path)
    try:
        conn.execute(
            """INSERT INTO branch_telemetry
               (timestamp, session_id, tool_branch, ai_family, model_tier, rung,
                pass_at_1, retry_count, latency_ms, error_code, gbnf_forced_token_rate, forced_rate_source, model_name, gguf, fault_detail)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
                float(gbnf_forced_token_rate or 0.0),
                str(forced_rate_source or ""),
                str(model_name or ""),
                str(gguf or ""),
                one_line(fault_detail),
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


def _proposal_for_cluster(branch: str, error_code: str, failures: int) -> Dict[str, Any]:
    low = f"{branch} {error_code}".lower()
    if "visual_gate" in low:
        slot_rules = {"kind": {"type": "string", "enum": ["entity", "block"]}, "render_sheet": {"type": "boolean"}}
        clamps = {"enums": {"op": ["visual_gate_check"]}, "ranges": {"distinct_colors_min": [30, 256]}}
        rule_text = "visual_gate_check requires rendered 2x2 SoM sheet and >= 30 distinct albedo colors before query."
        fix_formula = "Run render_rig_views + paint_pbr before visual_gate_check."
    elif "refine_detail_passes" in low:
        slot_rules = {"rig": {"type": "string", "minLength": 2, "maxLength": 64}}
        clamps = {"enums": {"op": ["refine_detail_passes"]}, "ranges": {"passes": [1, 4]}}
        rule_text = "studio_build.refine_detail_passes requires a valid compiled rig and bounded pass count [1, 4]."
        fix_formula = "Verify src/rigs/<rig>.rig.json exists via inspect_rig before refine_detail_passes."
    elif "package_pack" in low:
        slot_rules = {"version": {"type": "string", "pattern": r"[0-9]+\.[0-9]+\.[0-9]+"}}
        clamps = {"enums": {"op": ["package_pack"]}, "ranges": {"patch_bump": [1, 999]}}
        rule_text = "package_pack requires bumped [major, minor, patch] and passed visual_gate_check."
        fix_formula = "Run visual_gate_check and bump manifest patch version before package_pack."
    else:
        slot_rules = {"op": {"type": "string", "minLength": 2, "maxLength": 32}}
        clamps = {"enums": {"op": [branch.split(".")[-1][:32]]}}
        rule_text = f"Tighten schema bounds for {branch} to prevent {error_code}."
        fix_formula = f"Validate arguments and prerequisites for {branch} before execution."

    return {
        "tool_branch": branch,
        "error_code": error_code,
        "failures": failures,
        "validator_slot_rules": slot_rules,
        "compile_clamps_default": clamps,
        "rule_text": rule_text,
        "fix_formula": fix_formula,
    }


def emit_schema_patches(
    db_path: Path = RAG2_DB_PATH,
    out_path: Optional[Path] = None,
    *,
    min_cluster_failures: int = 3,
) -> Dict[str, Any]:
    """Generate concrete MuleValidator slot rules and compile_clamps defaults for >=3 failure clusters."""
    sc = branch_scorecard(db_path=db_path, min_cluster_failures=min_cluster_failures)
    clusters = list(sc["tightening_candidates"])

    # Also check bloom_steel / usage_log clusters if branch_telemetry is sparse
    conn = ensure_rag2_db(db_path)
    try:
        bloom_rows = conn.execute(
            "SELECT tool_name, error_code, frequency_count FROM bloom_steel WHERE frequency_count >= ? ORDER BY frequency_count DESC",
            (int(min_cluster_failures),),
        ).fetchall()
        seen = {(c["tool_branch"], c["error_code"]) for c in clusters}
        for tool, ecode, freq in bloom_rows:
            if (tool, ecode) not in seen:
                clusters.append({"tool_branch": tool, "error_code": ecode, "failures": int(freq)})
                seen.add((tool, ecode))
    finally:
        conn.close()

    proposals = [
        _proposal_for_cluster(c["tool_branch"], c["error_code"], c["failures"])
        for c in clusters
    ]

    opath = out_path or (REPO_ROOT / "data" / "schema_tightening_proposals.json")
    opath.parent.mkdir(parents=True, exist_ok=True)
    opath.write_text(json.dumps({"ok": True, "count": len(proposals), "proposals": proposals}, indent=2), encoding="utf-8", newline="\n")

    # Sync proposals into rag_recipes_fts
    conn = ensure_rag2_db(db_path)
    try:
        for p in proposals:
            conn.execute("DELETE FROM rag_recipes_fts WHERE error_code = ? AND gate = ?", (p["error_code"], p["tool_branch"]))
            conn.execute(
                "INSERT INTO rag_recipes_fts (error_code, gate, rule_text, fix_formula, golden_packet_json) VALUES (?, ?, ?, ?, ?)",
                (p["error_code"], p["tool_branch"], p["rule_text"], p["fix_formula"], json.dumps(p["compile_clamps_default"])),
            )
        conn.commit()
    finally:
        conn.close()

    return {"ok": True, "out_path": str(opath), "count": len(proposals), "proposals": proposals}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Branch-Level AI Benchmarking Scorecard.")
    parser.add_argument("--db", default="")
    parser.add_argument("--emit-schema-patches", action="store_true", help="Write schema_tightening_proposals.json and sync rag_recipes_fts.")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    db_path = Path(args.db) if args.db else RAG2_DB_PATH
    if args.emit_schema_patches:
        res = emit_schema_patches(db_path=db_path, out_path=Path(args.out) if args.out else None)
    else:
        res = branch_scorecard(db_path=db_path)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
