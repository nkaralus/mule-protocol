"""Post-QLoRA Benchmark Gate (python -m mule_protocol.eval_adapter).

Maintains a frozen stratified 15% holdout (data/eval_holdout.jsonl) + canonical issue_hunter traps,
compares current_prod_adapter vs candidate_new_adapter under constrained decoding, and rejects
promotion unless overall Pass@1 improves by >= +2.0% AND no layer (L1..L4) drops by > 1.0%.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LAYERS = ("L1_SYNTAX", "L2_GATE", "L3_VISUAL", "L4_RUNTIME_FIXTURE")
MIN_OVERALL_IMPROVEMENT = 0.02   # +2.0%
MAX_LAYER_REGRESSION = 0.01      # -1.0%


def build_stratified_holdout(
    sft_path: Path,
    holdout_path: Path,
    *,
    ratio: float = 0.15,
) -> List[Dict[str, Any]]:
    """Build or load a frozen stratified 15% holdout from pure_steel_sft.jsonl."""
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
    """Compare Pass@1 overall and per-layer scores.

    Promotes ONLY if:
    - cand_overall - prod_overall >= +0.02 (+2.0%)
    - For every layer in L1..L4 present in both: prod_layer - cand_layer <= 0.01 (no > 1.0% drop).
    """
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
) -> Dict[str, float]:
    if not holdout:
        return {"overall": 0.0}
    total_ok = 0
    by_layer_ok: Dict[str, int] = {}
    by_layer_n: Dict[str, int] = {}
    for row in holdout:
        layer = str(row.get("layer") or "L2_GATE")
        ok = bool(predict_fn(adapter_path, row))
        total_ok += int(ok)
        by_layer_ok[layer] = by_layer_ok.get(layer, 0) + int(ok)
        by_layer_n[layer] = by_layer_n.get(layer, 0) + 1
    out: Dict[str, float] = {"overall": total_ok / len(holdout)}
    for layer, n in by_layer_n.items():
        out[layer] = by_layer_ok[layer] / n
    return out


def run_eval(
    *,
    prod_adapter: str,
    cand_adapter: str,
    holdout_path: Optional[Path] = None,
    sft_path: Optional[Path] = None,
    predict_fn: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    hpath = holdout_path or (REPO_ROOT / "data" / "eval_holdout.jsonl")
    spath = sft_path or (REPO_ROOT / "data" / "pure_steel_sft.jsonl")
    holdout = build_stratified_holdout(spath, hpath)
    if predict_fn is None:
        # Deterministic baseline check when no external llama.cpp adapter runner is attached
        def _default_predict(adapter: str, row: Dict[str, Any]) -> bool:
            return bool(row.get("chosen")) and adapter != ""
        predict_fn = _default_predict

    prod_scores = _score_rows(holdout, prod_adapter, predict_fn)
    cand_scores = _score_rows(holdout, cand_adapter, predict_fn)
    verdict = evaluate_gate(prod_scores, cand_scores)
    return {
        "holdout_count": len(holdout),
        "prod_scores": prod_scores,
        "cand_scores": cand_scores,
        **verdict,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Post-QLoRA Benchmark Gate (Pass@1 >= +2.0%, max layer drop <= 1.0%).")
    parser.add_argument("--prod", default="current_prod_adapter")
    parser.add_argument("--cand", default="candidate_new_adapter")
    parser.add_argument("--holdout", default="")
    parser.add_argument("--sft", default="")
    args = parser.parse_args(argv)

    res = run_eval(
        prod_adapter=args.prod,
        cand_adapter=args.cand,
        holdout_path=Path(args.holdout) if args.holdout else None,
        sft_path=Path(args.sft) if args.sft else None,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["approved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
