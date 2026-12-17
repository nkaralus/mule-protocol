"""4-Quadrant gbnf_forced_token_rate Policy Compiler (python -m mule_protocol.branch_policy)."""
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


MIN_SAMPLES_FOR_LOCK = 10
CAGED_WEIGHT = 2.0  # Round 2 sampling weight for Q2 local_caged branches (consumed by export_bench)


def classify_quadrant(pass_at_1: float, forced_rate: float, sample_count: Optional[int] = None) -> Dict[str, Any]:
    """Classify (Pass@1, gbnf_forced_token_rate) into Q1..Q4 policy.

    local_locked needs pass_at_1 >= 0.85, forced_rate <= 0.15 AND sample_count >= MIN_SAMPLES_FOR_LOCK.
    A Q1 branch with fewer samples stays in probation (rung 1, unlocked) until enough live runs accumulate.
    sample_count=None skips the sample check (legacy two-argument callers).

    Round 2 promotion rule, enforced once sample_count >= MIN_SAMPLES_FOR_LOCK:
      pass_at_1 >= 0.85 and gbnf_forced_token_rate <= 0.15  -> local_locked
      0.65 <= pass_at_1 < 0.85                              -> probation
      pass_at_1 < 0.65                                      -> frontier_escalate (+ temper_schema clamp proposal)
    (pass_at_1 >= 0.85 with a forced rate > 0.15 stays local_caged.)
    """
    if sample_count is not None and sample_count >= MIN_SAMPLES_FOR_LOCK:
        if 0.65 <= pass_at_1 < 0.85:
            return {"quadrant": "MID", "mode": "probation", "rung": 1, "weight_multiplier": 1.0,
                    "min_samples": MIN_SAMPLES_FOR_LOCK, "sample_count": int(sample_count)}
        if pass_at_1 < 0.65:
            pol = {"quadrant": "Q3" if forced_rate <= 0.15 else "Q4", "mode": "frontier_escalate", "rung": 2,
                   "weight_multiplier": 1.25 if forced_rate <= 0.15 else 1.5, "boost_counterfactual": True,
                   "temper_proposal": True, "min_samples": MIN_SAMPLES_FOR_LOCK, "sample_count": int(sample_count)}
            if forced_rate > 0.15:
                pol["alert"] = "MISSING_JIG_ALERT"
            return pol
    if pass_at_1 >= 0.85 and forced_rate <= 0.15:
        if sample_count is not None and sample_count < MIN_SAMPLES_FOR_LOCK:
            return {
                "quadrant": "Q1", "mode": "probation", "rung": 1, "weight_multiplier": 1.0,
                "min_samples": MIN_SAMPLES_FOR_LOCK, "sample_count": int(sample_count),
            }
        return {"quadrant": "Q1", "mode": "local_locked", "rung": 1, "weight_multiplier": 1.0}
    if pass_at_1 >= 0.85 and forced_rate > 0.15:
        if sample_count is not None and sample_count < MIN_SAMPLES_FOR_LOCK:  # too few runs to call it caged
            return {
                "quadrant": "Q2", "mode": "probation", "rung": 1, "weight_multiplier": 1.0,
                "min_samples": MIN_SAMPLES_FOR_LOCK, "sample_count": int(sample_count),
            }
        return {"quadrant": "Q2", "mode": "local_caged", "rung": 1, "weight_multiplier": CAGED_WEIGHT, "tighten_clamps": True}
    if pass_at_1 < 0.65 and forced_rate <= 0.15:
        return {"quadrant": "Q3", "mode": "rung2_escalate", "rung": 2, "weight_multiplier": 1.25, "boost_counterfactual": True}
    if pass_at_1 < 0.65 and forced_rate > 0.15:
        return {"quadrant": "Q4", "mode": "missing_jig", "rung": 2, "weight_multiplier": 1.5, "alert": "MISSING_JIG_ALERT"}
    return {"quadrant": "MID", "mode": "hybrid", "rung": 1, "weight_multiplier": 1.0}


def load_caged_keys(routing_path: Optional[Path] = None) -> set:
    """Branch keys currently classified Q2 local_caged (pass_at_1 >= 0.85, forced rate > 0.15, >= 10 samples).

    Reads data/branch_routing.json (or `routing_path`). Re-derives from `routing` entries when present so a stale
    `caged_branches` list can never outvote the per-branch policy. Missing / unreadable file -> empty set.
    """
    p = routing_path or (REPO_ROOT / "data" / "branch_routing.json")
    try:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    routing = doc.get("routing")
    if isinstance(routing, dict) and routing:
        return {b for b, pol in routing.items() if isinstance(pol, dict) and pol.get("mode") == "local_caged"}
    return {str(b) for b in (doc.get("caged_branches") or [])}


DEFAULT_WINDOW = 20


def normalize_since_ts(since_ts: Optional[str]) -> str:
    """'' (no cutoff) or an ISO-8601 UTC string comparable with the telemetry `timestamp` column (naive input = UTC)."""
    if not since_ts:
        return ""
    try:
        dt = datetime.fromisoformat(str(since_ts).strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"--since-ts must be an ISO-8601 timestamp, got {since_ts!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def compile_branch_policy(
    *,
    db_path: Path = RAG2_DB_PATH,
    out_paths: Optional[List[Path]] = None,
    sync_forge2: bool = False,
    proposals_path: Optional[Path] = None,
    window: int = DEFAULT_WINDOW,
    since_ts: Optional[str] = None,
) -> Dict[str, Any]:
    """Read branch_telemetry & gauntlet_telemetry and compile data/branch_routing.json across Q1..Q4.

    Only a rolling window counts: the newest `window` rows per branch (per stage for gauntlet rows; 0 = every row) among
    rows stamped at or after `since_ts` (ISO-8601, e.g. the time a contract version was bumped), so rows measured under a
    since-fixed contract (pre-fix 0.0s) stop blocking promotion.
    """
    window = int(window)
    if window < 0:
        raise ValueError("window must be >= 0 (0 = all rows)")
    since = normalize_since_ts(since_ts)
    conn = ensure_rag2_db(db_path)
    agg: Dict[str, Dict[str, float]] = {}
    try:
        # The forced-token gate only counts rates measured under a real grammar sampler (llama.cpp GBNF). Rows tagged
        # forced_rate_source='hf_estimate' (HF/Unsloth conformance heuristic) are reported but never cage a branch.
        # Rows tagged 'not_applicable' (a branch with no grammar, e.g. the vision inspector) are excluded the same way.
        for branch, avg_p1, avg_rate, est_rate, n_real, n_na, cnt in conn.execute(
            """SELECT tool_branch, AVG(pass_at_1),
                      AVG(CASE WHEN COALESCE(forced_rate_source,'') NOT IN ('hf_estimate','not_applicable') THEN gbnf_forced_token_rate END),
                      AVG(CASE WHEN COALESCE(forced_rate_source,'') = 'hf_estimate' THEN gbnf_forced_token_rate END),
                      SUM(CASE WHEN COALESCE(forced_rate_source,'') NOT IN ('hf_estimate','not_applicable') THEN 1 ELSE 0 END),
                      SUM(CASE WHEN COALESCE(forced_rate_source,'') = 'not_applicable' THEN 1 ELSE 0 END), COUNT(*)
               FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY tool_branch ORDER BY timestamp DESC, id DESC) AS rn
                     FROM branch_telemetry
                     WHERE COALESCE(model_tier, '') NOT IN ('frontier_reference', 'external_lab') AND COALESCE(ai_family, '') != 'external_lab' AND timestamp >= ?)
               WHERE (? = 0 OR rn <= ?) GROUP BY tool_branch""",
            (since, window, window),
        ).fetchall():
            basis = ("llama_cpp_gbnf" if int(n_real or 0) else
                     "not_applicable" if int(n_na or 0) == int(cnt) else "hf_estimate_ignored")
            agg[branch] = {"p1": float(avg_p1 or 0.0), "rate": float(avg_rate or 0.0), "n": int(cnt),
                           "est": None if est_rate is None else float(est_rate), "basis": basis}

        for stage, avg_p1, avg_rate, cnt in conn.execute(
            """SELECT stage, AVG(pass_at_1), AVG(gbnf_forced_token_rate), COUNT(*)
               FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY stage ORDER BY timestamp DESC, id DESC) AS rn
                     FROM gauntlet_telemetry WHERE timestamp >= ?)
               WHERE (? = 0 OR rn <= ?) GROUP BY stage""",
            (since, window, window),
        ).fetchall():
            if stage in agg:
                n0 = agg[stage]["n"]
                n1 = int(cnt)
                tot = n0 + n1
                agg[stage] = {
                    "p1": (agg[stage]["p1"] * n0 + float(avg_p1 or 0.0) * n1) / tot,
                    "rate": (agg[stage]["rate"] * n0 + float(avg_rate or 0.0) * n1) / tot,
                    "n": tot,
                }
            else:
                agg[stage] = {"p1": float(avg_p1 or 0.0), "rate": float(avg_rate or 0.0), "n": int(cnt)}
    finally:
        conn.close()

    routing: Dict[str, Dict[str, Any]] = {}
    alerts: List[Dict[str, Any]] = []
    caged_branches: List[str] = []
    for branch, stats in sorted(agg.items()):
        p1 = round(stats["p1"], 4)
        rate = round(stats["rate"], 4)
        pol = classify_quadrant(p1, rate, int(stats["n"]))
        routing[branch] = {
            **pol,
            "pass_at_1": p1,
            "gbnf_forced_token_rate": rate,
            "calls": int(stats["n"]),
            "forced_rate_basis": stats.get("basis", "llama_cpp_gbnf"),
            **({"gbnf_forced_token_rate_hf_estimate": round(stats["est"], 4)} if stats.get("est") is not None else {}),
        }
        if pol["mode"] == "local_caged":
            caged_branches.append(branch)
        if pol.get("alert") == "MISSING_JIG_ALERT":
            alerts.append({"tool_branch": branch, "pass_at_1": p1, "gbnf_forced_token_rate": rate, "alert": "MISSING_JIG_ALERT"})

    doc = {
        "ok": True,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "window": window,
        "since_ts": since or None,
        "routing": routing,
        "caged_branches": caged_branches,
        "alerts": alerts,
    }
    targets = out_paths
    if targets is None:
        targets = [REPO_ROOT / "data" / "branch_routing.json"]
        bf2_data = REPO_ROOT.parent / "bedrock-forge-2" / "data"
        if sync_forge2 and (REPO_ROOT.parent / "bedrock-forge-2").is_dir():  # opt-in: this repo never writes into forge-2 unasked
            targets.append(bf2_data / "branch_routing.json")
    escalated = sorted(b for b, pol in routing.items() if pol.get("mode") == "frontier_escalate")
    doc["local_locked"] = sorted(b for b, pol in routing.items() if pol.get("mode") == "local_locked")
    doc["frontier_escalate"] = escalated
    if escalated:  # temper_schema clamp proposals for every escalated branch (reviewed / applied via temper_schema, never auto-applied here)
        from mule_protocol.temper_schema import branch_clamp_proposals
        props = branch_clamp_proposals({b: routing[b] for b in escalated})
        ppath = proposals_path or (REPO_ROOT / "data" / "branch_clamp_proposals.json")
        ppath.parent.mkdir(parents=True, exist_ok=True)
        ppath.write_text(json.dumps({"proposals": props}, indent=2), encoding="utf-8", newline="\n")
        doc["clamp_proposals_path"] = str(ppath)
    for p in targets:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=2), encoding="utf-8", newline="\n")

    return {**doc, "out_paths": [str(p) for p in targets]}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="4-Quadrant gbnf_forced_token_rate Policy Compiler.")
    parser.add_argument("--db", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--compile", action="store_true", help="accepted for symmetry with the docs; compiling is the default action")
    parser.add_argument("--sync-forge2", action="store_true", help="also write bedrock-forge-2/data/branch_routing.json (off by default)")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help="rolling window: newest N telemetry rows per branch (default 20; 0 = all rows)")
    parser.add_argument("--since-ts", default="", help="ISO-8601 cutoff (e.g. a contract version bump): older rows are ignored")
    args = parser.parse_args(argv)
    res = compile_branch_policy(
        window=args.window,
        since_ts=args.since_ts or None,
        sync_forge2=args.sync_forge2,
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
        out_paths=[Path(args.out)] if args.out else None,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
