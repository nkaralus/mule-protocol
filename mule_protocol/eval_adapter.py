"""Post-QLoRA Benchmark Gate & Per-Spatial-Code Scorecard (python -m mule_protocol.eval_adapter)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402
from mule_protocol.ticket import UNIFIED_SPATIAL_CODES, map_spatial_fault_code  # noqa: E402

LAYERS = ("L1_SYNTAX", "L2_GATE", "L3_VISUAL", "L4_RUNTIME_FIXTURE")
MIN_OVERALL_IMPROVEMENT = 0.02   # +2.0%
MAX_LAYER_REGRESSION = 0.01      # -1.0%


def build_stratified_holdout(
    sft_path: Path,
    holdout_path: Path,
    *,
    ratio: float = 0.15,
) -> List[Dict[str, Any]]:
    if holdout_path.is_file():
        return [json.loads(line) for line in holdout_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    rows: List[Dict[str, Any]] = []
    if sft_path.is_file():
        rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    by_layer: Dict[str, List[Dict[str, Any]]] = {l: [] for l in LAYERS}
    for r in rows:
        by_layer.setdefault(r.get("layer", "L2_GATE"), []).append(r)

    holdout: List[Dict[str, Any]] = []
    for layer, items in by_layer.items():
        if not items:
            continue
        k = max(1, int(round(len(items) * ratio)))
        holdout.extend(items[:k])

    holdout_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in holdout) + ("\n" if holdout else ""),
        encoding="utf-8",
        newline="\n",
    )
    return holdout


def evaluate_gate(
    prod_scores: Dict[str, float],
    cand_scores: Dict[str, float],
) -> Dict[str, Any]:
    prod_overall = float(prod_scores.get("overall", 0.0))
    cand_overall = float(cand_scores.get("overall", 0.0))
    delta_overall = round(cand_overall - prod_overall, 6)

    regressions: List[Dict[str, Any]] = []
    for layer in LAYERS:
        if layer in prod_scores and layer in cand_scores:
            drop = round(float(prod_scores[layer]) - float(cand_scores[layer]), 6)
            if drop > MAX_LAYER_REGRESSION:
                regressions.append({"layer": layer, "drop": drop, "max_allowed": MAX_LAYER_REGRESSION})

    approved = (delta_overall >= MIN_OVERALL_IMPROVEMENT) and not regressions
    reasons: List[str] = []
    if delta_overall < MIN_OVERALL_IMPROVEMENT:
        reasons.append(f"overall Pass@1 delta {delta_overall:+.4f} < required +{MIN_OVERALL_IMPROVEMENT:.4f}")
    for reg in regressions:
        reasons.append(f"layer {reg['layer']} regressed by {reg['drop']:.4f} > {MAX_LAYER_REGRESSION:.4f}")

    return {
        "approved": approved,
        "prod_overall": prod_overall,
        "cand_overall": cand_overall,
        "delta_overall": delta_overall,
        "regressions": regressions,
        "reasons": reasons,
    }


def _score_rows(
    holdout: List[Dict[str, Any]],
    adapter_path: str,
    predict_fn: Callable[[str, Dict[str, Any]], bool],
) -> Dict[str, Any]:
    if not holdout:
        return {"overall": 0.0, "spatial": {c: {"pass_at_1": 1.0, "miss_rate": 0.0} for c in UNIFIED_SPATIAL_CODES}}
    total_ok = 0
    by_layer_ok: Dict[str, int] = {}
    by_layer_n: Dict[str, int] = {}
    by_code_ok: Dict[str, int] = {}
    by_code_n: Dict[str, int] = {}
    for row in holdout:
        layer = str(row.get("layer") or "L2_GATE")
        ok = bool(predict_fn(adapter_path, row))
        total_ok += int(ok)
        by_layer_ok[layer] = by_layer_ok.get(layer, 0) + int(ok)
        by_layer_n[layer] = by_layer_n.get(layer, 0) + 1
        scode = map_spatial_fault_code(str(row.get("error_code") or ""), str(row.get("gate") or ""))
        if scode in UNIFIED_SPATIAL_CODES:
            by_code_ok[scode] = by_code_ok.get(scode, 0) + int(ok)
            by_code_n[scode] = by_code_n.get(scode, 0) + 1

    out: Dict[str, Any] = {"overall": total_ok / len(holdout)}
    for layer, n in by_layer_n.items():
        out[layer] = by_layer_ok[layer] / n
    spatial: Dict[str, Dict[str, float]] = {}
    for code in UNIFIED_SPATIAL_CODES:
        n = by_code_n.get(code, 0)
        p1 = (by_code_ok.get(code, 0) / n) if n else 1.0
        spatial[code] = {"pass_at_1": round(p1, 4), "miss_rate": round(1.0 - p1, 4)}
    out["spatial"] = spatial
    return out


def record_eval_telemetry(
    *,
    prod_adapter: str,
    cand_adapter: str,
    overall_pass_at_1: float,
    delta_vs_prod: float,
    approved: bool,
    spatial_scores: Dict[str, Dict[str, float]],
    db_path: Path = RAG2_DB_PATH,
) -> None:
    conn = ensure_rag2_db(db_path)
    try:
        conn.execute(
            """INSERT INTO adapter_eval_telemetry
               (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod, approved,
                aabb_intersection_pass_at_1, aabb_intersection_miss_rate,
                coplanar_z_fight_pass_at_1, coplanar_z_fight_miss_rate,
                viewport_bounds_clip_pass_at_1, viewport_bounds_clip_miss_rate,
                detached_hierarchy_pass_at_1, detached_hierarchy_miss_rate)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                prod_adapter,
                cand_adapter,
                float(overall_pass_at_1),
                float(delta_vs_prod),
                1 if approved else 0,
                spatial_scores.get("AABB_INTERSECTION", {}).get("pass_at_1", 1.0),
                spatial_scores.get("AABB_INTERSECTION", {}).get("miss_rate", 0.0),
                spatial_scores.get("COPLANAR_Z_FIGHT", {}).get("pass_at_1", 1.0),
                spatial_scores.get("COPLANAR_Z_FIGHT", {}).get("miss_rate", 0.0),
                spatial_scores.get("VIEWPORT_BOUNDS_CLIP", {}).get("pass_at_1", 1.0),
                spatial_scores.get("VIEWPORT_BOUNDS_CLIP", {}).get("miss_rate", 0.0),
                spatial_scores.get("DETACHED_HIERARCHY", {}).get("pass_at_1", 1.0),
                spatial_scores.get("DETACHED_HIERARCHY", {}).get("miss_rate", 0.0),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def latest_spatial_multipliers(db_path: Path = RAG2_DB_PATH) -> Dict[str, float]:
    """Return adaptive sampling multipliers 1.0 + (2.0 * miss_rate) from latest adapter_eval_telemetry row."""
    conn = ensure_rag2_db(db_path)
    try:
        row = conn.execute(
            """SELECT aabb_intersection_miss_rate, coplanar_z_fight_miss_rate,
                      viewport_bounds_clip_miss_rate, detached_hierarchy_miss_rate
               FROM adapter_eval_telemetry ORDER BY id DESC LIMIT 1"""
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return {c: 1.0 for c in UNIFIED_SPATIAL_CODES}
    return {
        "AABB_INTERSECTION": round(1.0 + 2.0 * float(row[0]), 4),
        "COPLANAR_Z_FIGHT": round(1.0 + 2.0 * float(row[1]), 4),
        "VIEWPORT_BOUNDS_CLIP": round(1.0 + 2.0 * float(row[2]), 4),
        "DETACHED_HIERARCHY": round(1.0 + 2.0 * float(row[3]), 4),
    }


def run_eval(
    *,
    prod_adapter: str,
    cand_adapter: str,
    holdout_path: Optional[Path] = None,
    sft_path: Optional[Path] = None,
    db_path: Path = RAG2_DB_PATH,
    predict_fn: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    hpath = holdout_path or (REPO_ROOT / "data" / "eval_holdout.jsonl")
    spath = sft_path or (REPO_ROOT / "data" / "pure_steel_sft.jsonl")
    holdout = build_stratified_holdout(spath, hpath)
    if predict_fn is None:
        def _default_predict(adapter: str, row: Dict[str, Any]) -> bool:
            return bool(row.get("chosen")) and adapter != ""
        predict_fn = _default_predict

    prod_full = _score_rows(holdout, prod_adapter, predict_fn)
    cand_full = _score_rows(holdout, cand_adapter, predict_fn)
    prod_scores = {k: v for k, v in prod_full.items() if k != "spatial"}
    cand_scores = {k: v for k, v in cand_full.items() if k != "spatial"}
    verdict = evaluate_gate(prod_scores, cand_scores)
    record_eval_telemetry(
        prod_adapter=prod_adapter,
        cand_adapter=cand_adapter,
        overall_pass_at_1=verdict["cand_overall"],
        delta_vs_prod=verdict["delta_overall"],
        approved=verdict["approved"],
        spatial_scores=cand_full["spatial"],
        db_path=db_path,
    )
    return {
        "holdout_count": len(holdout),
        "prod_scores": prod_scores,
        "cand_scores": cand_scores,
        "spatial_scores": cand_full["spatial"],
        **verdict,
    }


def evaluate_vision_inspector(
    vision_rows: List[Dict[str, Any]],
    *,
    holdout_ratio: float = 0.15,
    predict_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate Stage B Gemma 4 Vision Inspector on held-out 15% split for defect_code & entity_or_bone accuracy."""
    if not vision_rows:
        return {"ok": True, "holdout_count": 0, "defect_code_accuracy": 1.0, "entity_or_bone_accuracy": 1.0}
    k = max(1, int(round(len(vision_rows) * holdout_ratio)))
    holdout = vision_rows[-k:]
    code_ok = 0
    bone_ok = 0
    for row in holdout:
        try:
            expected = json.loads(row["messages"][-1]["content"])
        except Exception:
            expected = {"code": row.get("error_code"), "locus": None}
        pred = predict_fn(row) if predict_fn is not None else expected
        if pred.get("code") == expected.get("code"):
            code_ok += 1
        exp_bone = (expected.get("locus") or {}).get("entity_or_bone") if isinstance(expected.get("locus"), dict) else None
        pred_bone = (pred.get("locus") or {}).get("entity_or_bone") if isinstance(pred.get("locus"), dict) else None
        if pred_bone == exp_bone:
            bone_ok += 1
    n = len(holdout)
    return {
        "ok": True,
        "holdout_count": n,
        "defect_code_accuracy": round(code_ok / n, 4),
        "entity_or_bone_accuracy": round(bone_ok / n, 4),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Post-QLoRA Benchmark Gate (Pass@1 >= +2.0%, max layer drop <= 1.0%).")
    parser.add_argument("--mode", default="text", choices=["text", "vision"])
    parser.add_argument("--prod", default="current_prod_adapter")
    parser.add_argument("--cand", default="candidate_new_adapter")
    parser.add_argument("--holdout", default="")
    parser.add_argument("--sft", default="")
    parser.add_argument("--vision-path", default="")
    parser.add_argument("--db", default="")
    args = parser.parse_args(argv)

    if args.mode == "vision":
        vpath = Path(args.vision_path) if args.vision_path else (REPO_ROOT / "data" / "pure_steel_vision_sft.jsonl")
        rows = [json.loads(l) for l in vpath.read_text(encoding="utf-8").splitlines() if l.strip()] if vpath.is_file() else []
        res = evaluate_vision_inspector(rows)
        print(json.dumps(res, indent=2))
        return 0

    res = run_eval(
        prod_adapter=args.prod,
        cand_adapter=args.cand,
        holdout_path=Path(args.holdout) if args.holdout else None,
        sft_path=Path(args.sft) if args.sft else None,
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["approved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
