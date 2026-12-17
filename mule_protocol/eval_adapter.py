"""Post-QLoRA Benchmark Gate & Per-Spatial-Code Scorecard (python -m mule_protocol.eval_adapter)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402
from mule_protocol.ticket import UNIFIED_SPATIAL_CODES, map_spatial_fault_code  # noqa: E402
from mule_protocol.ticket_prompt import REMEDIATION_SYSTEM, chatml_with_answer, ticket_for_row  # noqa: E402

LAYERS = ("L1_SYNTAX", "L2_GATE", "L3_VISUAL", "L4_RUNTIME_FIXTURE")
MIN_OVERALL_IMPROVEMENT = 0.02   # +2.0%

# Stage B (vision inspector) promotion gate: strict improvement over the adapter-disabled base, an absolute floor and a
# minimum held-out size. A tie with base (or a tiny holdout) must never record promoted=True.
VISION_MIN_IMPROVEMENT = 0.05
VISION_MIN_ACCURACY = 0.50
VISION_MIN_HOLDOUT = 15


def vision_gate(tuned_acc: float, base_acc: float, holdout_count: int) -> bool:
    return (holdout_count >= VISION_MIN_HOLDOUT and tuned_acc >= VISION_MIN_ACCURACY
            and round(tuned_acc - base_acc, 6) >= VISION_MIN_IMPROVEMENT)
MAX_LAYER_REGRESSION = 0.01      # -1.0%
MAX_CANARY_REGRESSION = 0.015    # -1.5%
# bootstrap_mode: no prior promoted adapter exists on disk (prod == base_model). The candidate is still compared with the
# base model (+2.0% rule), but may also be promoted on absolute quality alone.
BOOTSTRAP_MIN_OVERALL = 0.70
BOOTSTRAP_MIN_L1 = 0.95
HOLDOUT_TARGET = 64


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
    *,
    prod_canary: Optional[float] = None,
    cand_canary: Optional[float] = None,
    bootstrap: bool = False,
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

    canary_drop = None
    if prod_canary is not None and cand_canary is not None:
        canary_drop = round(float(prod_canary) - float(cand_canary), 6)

    canary_ok = canary_drop is None or canary_drop <= MAX_CANARY_REGRESSION
    approved = (delta_overall >= MIN_OVERALL_IMPROVEMENT) and not regressions and canary_ok
    bootstrap_promoted = False
    if bootstrap and not approved:
        # bootstrap_mode: promote cleanly on absolute quality with ZERO layer regression against the base-model baseline
        strict_regress = [l for l in LAYERS if l in prod_scores and l in cand_scores
                          and float(cand_scores[l]) < float(prod_scores[l]) - 1e-9]
        bootstrap_promoted = (cand_overall >= BOOTSTRAP_MIN_OVERALL
                              and float(cand_scores.get("L1_SYNTAX", 0.0)) >= BOOTSTRAP_MIN_L1
                              and not strict_regress and canary_ok)
        approved = bootstrap_promoted
    reasons: List[str] = []
    if bootstrap_promoted:
        reasons.append(f"bootstrap_mode: no prior promoted adapter; overall {cand_overall:.4f} >= {BOOTSTRAP_MIN_OVERALL} and "
                       f"L1_SYNTAX {float(cand_scores.get('L1_SYNTAX', 0.0)):.4f} >= {BOOTSTRAP_MIN_L1} with zero layer regression")
    elif delta_overall < MIN_OVERALL_IMPROVEMENT:
        reasons.append(f"overall Pass@1 delta {delta_overall:+.4f} < required +{MIN_OVERALL_IMPROVEMENT:.4f}")
        if bootstrap:
            reasons.append(f"bootstrap_mode: absolute promotion needs overall >= {BOOTSTRAP_MIN_OVERALL}, "
                           f"L1_SYNTAX >= {BOOTSTRAP_MIN_L1} and zero layer regression")
    for reg in ([] if bootstrap_promoted else regressions):
        reasons.append(f"layer {reg['layer']} regressed by {reg['drop']:.4f} > {MAX_LAYER_REGRESSION:.4f}")
    if canary_drop is not None and canary_drop > MAX_CANARY_REGRESSION:
        reasons.append(f"canary Pass@1 regressed by {canary_drop:.4f} > {MAX_CANARY_REGRESSION:.4f}")

    return {
        "approved": approved,
        "bootstrap_mode": bool(bootstrap),
        "bootstrap_promoted": bootstrap_promoted,
        "prod_overall": prod_overall,
        "cand_overall": cand_overall,
        "delta_overall": delta_overall,
        "canary_drop": canary_drop,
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
        scode = _holdout_spatial_code(row)  # the reference patch's own code first (same bucketing as the holdout builder)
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
    gbnf_forced_token_rate: float = 0.0,
    layer_scores: Optional[Dict[str, float]] = None,
    eval_mode: str = "mock",
    json_parse_rate: float = -1.0,
    defect_code_accuracy: float = -1.0,
    entity_or_bone_accuracy: float = -1.0,
    canary_delta: Optional[float] = None,
    raw_mule_pass_rate: Optional[float] = None,
    bootstrap_mode: Optional[bool] = None,
    holdout_count: Optional[int] = None,
) -> None:
    conn = ensure_rag2_db(db_path)
    try:
        have = {r[1] for r in conn.execute("PRAGMA table_info(adapter_eval_telemetry)")}
        for col, typ in (("bootstrap_mode", "INTEGER"), ("holdout_count", "INTEGER")):
            if col not in have:
                conn.execute(f"ALTER TABLE adapter_eval_telemetry ADD COLUMN {col} {typ}")
        conn.execute(
            """INSERT INTO adapter_eval_telemetry
               (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod, approved,
                aabb_intersection_pass_at_1, aabb_intersection_miss_rate,
                coplanar_z_fight_pass_at_1, coplanar_z_fight_miss_rate,
                viewport_bounds_clip_pass_at_1, viewport_bounds_clip_miss_rate,
                detached_hierarchy_pass_at_1, detached_hierarchy_miss_rate,
                gbnf_forced_token_rate, layer_scores_json, eval_mode,
                json_parse_rate, defect_code_accuracy, entity_or_bone_accuracy)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
                float(gbnf_forced_token_rate),
                json.dumps(layer_scores or {}, sort_keys=True),
                str(eval_mode),
                float(json_parse_rate),
                float(defect_code_accuracy),
                float(entity_or_bone_accuracy),
            ),
        )
        if canary_delta is not None:
            conn.execute("UPDATE adapter_eval_telemetry SET canary_delta = ? WHERE id = last_insert_rowid()",
                         (float(canary_delta),))
        if raw_mule_pass_rate is not None:
            conn.execute("UPDATE adapter_eval_telemetry SET raw_mule_pass_rate = ? WHERE id = last_insert_rowid()",
                         (float(raw_mule_pass_rate),))
        if bootstrap_mode is not None:
            conn.execute("UPDATE adapter_eval_telemetry SET bootstrap_mode = ? WHERE id = last_insert_rowid()",
                         (1 if bootstrap_mode else 0,))
        if holdout_count is not None:
            conn.execute("UPDATE adapter_eval_telemetry SET holdout_count = ? WHERE id = last_insert_rowid()",
                         (int(holdout_count),))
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
               FROM adapter_eval_telemetry WHERE eval_mode NOT LIKE 'vision%' ORDER BY id DESC LIMIT 1"""
        ).fetchone()  # Stage B vision rows carry no spatial miss rates (all 0.0) and must not mask Stage A's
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
    canary_path: Optional[Path] = None,
    db_path: Path = RAG2_DB_PATH,
    predict_fn: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    forced_rate_fn: Optional[Callable[[], float]] = None,
    eval_mode: str = "mock",
    raw_rate_fn: Optional[Callable[[], Optional[float]]] = None,
    bootstrap_mode: Optional[bool] = None,
) -> Dict[str, Any]:
    """`bootstrap_mode` None = auto: on when the production side is the base model (no promoted adapter on disk)."""
    if bootstrap_mode is None:
        bootstrap_mode = prod_adapter == BASE_MODEL_LABEL
    hpath = holdout_path or (REPO_ROOT / "data" / "eval_holdout.jsonl")
    spath = sft_path or (REPO_ROOT / "data" / "pure_steel_sft.jsonl")
    cpath = canary_path or (REPO_ROOT / "data" / "canary_bench.jsonl")
    holdout = build_stratified_holdout(spath, hpath)
    canary_rows = [json.loads(l) for l in cpath.read_text(encoding="utf-8").splitlines() if l.strip()] if cpath.is_file() else []

    if predict_fn is None:
        def _default_predict(adapter: str, row: Dict[str, Any]) -> bool:
            return bool(row.get("chosen") or row.get("expected")) and adapter != ""
        predict_fn = _default_predict

    prod_full = _score_rows(holdout, prod_adapter, predict_fn)
    cand_full = _score_rows(holdout, cand_adapter, predict_fn)
    prod_canary = (sum(1 for r in canary_rows if predict_fn(prod_adapter, r)) / len(canary_rows)) if canary_rows else None
    cand_canary = (sum(1 for r in canary_rows if predict_fn(cand_adapter, r)) / len(canary_rows)) if canary_rows else None

    prod_scores = {k: v for k, v in prod_full.items() if k != "spatial"}
    cand_scores = {k: v for k, v in cand_full.items() if k != "spatial"}
    verdict = evaluate_gate(prod_scores, cand_scores, prod_canary=prod_canary, cand_canary=cand_canary,
                            bootstrap=bool(bootstrap_mode))
    forced_rate = float(forced_rate_fn()) if forced_rate_fn is not None else 0.0
    raw_rate = raw_rate_fn() if raw_rate_fn is not None else None
    record_eval_telemetry(
        prod_adapter=prod_adapter,
        cand_adapter=cand_adapter,
        overall_pass_at_1=verdict["cand_overall"],
        delta_vs_prod=verdict["delta_overall"],
        approved=verdict["approved"],
        spatial_scores=cand_full["spatial"],
        db_path=db_path,
        gbnf_forced_token_rate=forced_rate,
        layer_scores=cand_scores,
        eval_mode=eval_mode,
        canary_delta=(round(cand_canary - prod_canary, 6) if prod_canary is not None and cand_canary is not None else None),
        raw_mule_pass_rate=raw_rate,
        bootstrap_mode=bool(bootstrap_mode),
        holdout_count=len(holdout),
    )
    return {
        "eval_mode": eval_mode,
        "functional_pass_at_1": verdict["cand_overall"],
        "raw_mule_pass_rate": raw_rate,
        "raw_mule_pass_target": RAW_MULE_PASS_TARGET,
        "raw_mule_pass_ok": (raw_rate >= RAW_MULE_PASS_TARGET) if raw_rate is not None else None,
        "gbnf_forced_token_rate": forced_rate,
        "canary_count": len(canary_rows),
        "prod_canary": prod_canary,
        "cand_canary": cand_canary,
        "holdout_count": len(holdout),
        "prod_scores": prod_scores,
        "cand_scores": cand_scores,
        "spatial_scores": cand_full["spatial"],
        **verdict,
    }


def build_blind_vision_prompt(
    som_image_path: str,
    asset_spec: Dict[str, Any],
    legend: Optional[List[Dict[str, Any]]] = None,
    view: str = "sheet",
) -> Dict[str, Any]:
    """Build a blind Gemma 4 Vision Inspector payload: ONLY the SoM image (2x2 sheet or 320x320 zoom), a neutral
    asset spec and the [SoM #ID -> Bone Name] legend that maps the numbered pins to exact bone names.

    Strips Builder patch rationales, diffs, and ground-truth fault labels to prevent confirmation bias.
    """
    neutral_keys = ("identifier", "kind", "bone_count", "texture_width", "texture_height", "stem")
    neutral_spec = {k: asset_spec[k] for k in neutral_keys if k in asset_spec}
    legend = [dict(e) for e in (legend or [])]
    what = ("320x320 close-up crop of the suspect region (pins keep their sheet ids)" if view == "zoom"
            else "2x2 Set-of-Mark sheet (FRONT, SIDE, TOP, ISO)")
    instruction = (
        f"Inspect this {what} against the neutral asset spec. Numbered pins mark the bones; use the legend to name them.\n"
        'Reply with ONLY JSON: {"verdict": "APPROVE"|"REJECT", "code": <defect code, or "CLEAN" when the rig is fine>, '
        '"locus": {"entity_or_bone": <exact bone name from the legend, or "none">}}.'
    )
    return {"image": str(som_image_path), "view": view, "neutral_spec": neutral_spec, "legend": legend,
            "instruction": instruction}


def vision_prompt_text(blind: Dict[str, Any]) -> str:
    """The single text prompt shared by the vision SFT export and the live eval (1-for-1)."""
    from mule_protocol.som_pins import legend_lines

    text = blind["instruction"] + "\nNeutral spec: " + json.dumps(blind["neutral_spec"], sort_keys=True)
    if blind.get("legend"):
        text += "\nLegend:\n" + legend_lines(blind["legend"])
    return text


_VISION_CODES = frozenset(UNIFIED_SPATIAL_CODES) | {
    "HIERARCHY_CYCLE_OR_ORPHAN", "PIVOT_SOCKET_DETACH", "COMPOUND_KINEMATIC_CLIP", "MOLANG_QUERY_OR_LINK_BROKEN",
    "MIRROR_INFLATE_TRAP", "UV_BLEED_OVERLAP",
}
_CODE_ALIASES = {
    "Z_FIGHT": "COPLANAR_Z_FIGHT", "ZFIGHT": "COPLANAR_Z_FIGHT", "COPLANAR": "COPLANAR_Z_FIGHT",
    "AABB": "AABB_INTERSECTION", "OVERLAP": "AABB_INTERSECTION", "SOLID_OVERLAP": "AABB_INTERSECTION",
    "VIEWPORT": "VIEWPORT_BOUNDS_CLIP", "VIEWPORT_CLIP": "VIEWPORT_BOUNDS_CLIP", "BOUNDS_CLIP": "VIEWPORT_BOUNDS_CLIP",
    "DETACHED": "DETACHED_HIERARCHY", "FLOATING": "DETACHED_HIERARCHY", "ORPHAN": "HIERARCHY_CYCLE_OR_ORPHAN",
    "PIVOT_DETACH": "PIVOT_SOCKET_DETACH", "MIRROR_INFLATE": "MIRROR_INFLATE_TRAP", "UV_BLEED": "UV_BLEED_OVERLAP",
    "NONE": None, "NULL": None, "N/A": None, "": None, "CLEAN": None,
    "HIERARCHY_CYCLE_OR_ORPHAN": "DETACHED_HIERARCHY", "EYE_RELIEF": "EYE_RELIEF_VIOLATION",
}
# Engine ticket codes (constrain.CODE_ALIASES: COPLANAR_Z_FIGHT <- Z_FIGHTING, VIEWPORT_BOUNDS_CLIP <- SCALE_BOUND_FAIL) are
# the same fault under the bus's own name; the single source of truth is constrain, so a vision answer in either vocabulary
# grades the same.
from mule_protocol.constrain import CODE_ALIASES as _ENGINE_CODE_ALIASES  # noqa: E402
for _canon, _als in _ENGINE_CODE_ALIASES.items():
    for _a in _als:
        _CODE_ALIASES.setdefault(_a, _canon)

# The closed answer set for render_rig_views (None = CLEAN after normalize_defect_code). The first six are the R&D contract;
# the last three are the engine codes present in data/pure_steel_vision_sft.jsonl (21 of 292 rows), kept so those rows stay
# answerable. Anything else is OUT_OF_ENUM, not merely a wrong code.
VISION_ENUM_CODES = (
    "CLEAN", "AABB_INTERSECTION", "COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "DETACHED_HIERARCHY", "EYE_RELIEF_VIOLATION",
    "PIVOT_SOCKET_DETACH", "MIRROR_INFLATE_TRAP", "UV_BLEED_OVERLAP",
)
_FENCE = re.compile(r"```(?:json|JSON)?\s*|```")


def vision_code_in_enum(code: Any) -> bool:
    """True when `code` (raw or normalized) folds onto VISION_ENUM_CODES; None / CLEAN count as CLEAN."""
    c = normalize_defect_code(code)
    return c is None or c in VISION_ENUM_CODES


def normalize_defect_code(code: Any) -> Optional[str]:
    """Case/whitespace-insensitive defect code with alias folding; unknown codes pass through upper-cased."""
    if code is None:
        return None
    c = re.sub(r"[\s\-]+", "_", str(code).strip().upper())
    if c in _CODE_ALIASES:
        return _CODE_ALIASES[c]
    return c


_BONE_PREFIX = re.compile(r"^(?:(?:entity_or_bone|entity|bone|bones|node|geometry|geo)\s*[:/.]\s*|[a-z0-9_]+:)+")


def normalize_bone(value: Any) -> Optional[str]:
    """Case/whitespace-insensitive bone/entity id with label and namespace prefixes dropped:
    'Bone: wheel_L', 'entity:axiom:airship_helm', 'geometry.helm/wheel' all compare on the bare id."""
    if value is None:
        return None
    v = _BONE_PREFIX.sub("", str(value).strip().lower())
    v = re.sub(r"\s+", "_", v.strip())
    v = v.rsplit("/", 1)[-1] if "/" in v else v
    return None if v in ("", "none", "null", "n/a") else v  # "none" = no defective bone (CLEAN rigs)


def parse_vision_response(text: str) -> Tuple[Dict[str, Any], bool]:
    """Strip markdown fences, extract the first decodable {...} object, normalize verdict/code/bone.

    Returns (prediction, parsed_ok). parsed_ok is False when no JSON object could be decoded.
    """
    cleaned = _FENCE.sub("", _THINK.sub("", text or ""))
    dec = json.JSONDecoder()
    obj: Optional[Dict[str, Any]] = None
    for chunk in _balanced_objects(cleaned):  # first balanced {...} that decodes to a dict
        try:
            cand = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(cand, dict):
            obj = cand
            break
    if obj is None:  # fallback: lenient decode from any "{" (e.g. trailing garbage inside the braces)
        for m in re.finditer(r"\{", cleaned):
            try:
                cand, _ = dec.raw_decode(cleaned, m.start())
            except ValueError:
                continue
            if isinstance(cand, dict):
                obj = cand
                break
    if obj is None:
        return {}, False
    obj = {str(k).strip().lower(): v for k, v in obj.items()}
    if obj.get("verdict") is not None:
        obj["verdict"] = str(obj["verdict"]).strip().upper()
    obj["code"] = normalize_defect_code(obj.get("code"))
    loc = obj.get("locus")
    if isinstance(loc, dict):
        loc = {str(k).strip().lower(): v for k, v in loc.items()}
        loc["entity_or_bone"] = normalize_bone(loc.get("entity_or_bone"))
        obj["locus"] = loc
    return obj, True


def evaluate_vision_inspector(
    vision_rows: List[Dict[str, Any]],
    *,
    holdout_ratio: float = 0.15,
    predict_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate Stage B Gemma 4 Vision Inspector on held-out 15% split for defect_code & entity_or_bone accuracy."""
    if not vision_rows:
        return {"ok": True, "holdout_count": 0, "defect_code_accuracy": 1.0, "entity_or_bone_accuracy": 1.0, "json_parse_rate": 1.0}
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
        if not isinstance(pred, dict):
            pred = {}
        if normalize_defect_code(pred.get("code")) == normalize_defect_code(expected.get("code")):
            code_ok += 1
        exp_bone = normalize_bone((expected.get("locus") or {}).get("entity_or_bone")) if isinstance(expected.get("locus"), dict) else None
        pred_bone = normalize_bone((pred.get("locus") or {}).get("entity_or_bone")) if isinstance(pred.get("locus"), dict) else None
        if pred_bone == exp_bone:
            bone_ok += 1
    n = len(holdout)
    return {
        "ok": True,
        "holdout_count": n,
        "defect_code_accuracy": round(code_ok / n, 4),
        "entity_or_bone_accuracy": round(bone_ok / n, 4),
        "json_parse_rate": 1.0,  # offline/mock predictions are structured; real runs overwrite this
    }


# ---------------------------------------------------------------------------
# Real 4-bit inference (Unsloth). Imported lazily so offline tests / --mock never need torch.
# ---------------------------------------------------------------------------
_WS = re.compile(r"\s*")
_NEUTRAL_RX = {
    "identifier": r'"identifier"\s*:\s*"([^"]+)"',
    "kind": r'"kind"\s*:\s*"([^"]+)"',
    "bone_count": r'"bone_count"\s*:\s*(\d+)',
    "texture_width": r'"texture_width"\s*:\s*(\d+)',
    "texture_height": r'"texture_height"\s*:\s*(\d+)',
}


def _free_cuda() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # pragma: no cover - torch missing means nothing to free
        pass
    gc.collect()


def _valid_prefix_len(text: str, keys: List[str]) -> int:
    """Index of the first character that breaks the one-line JSON object skeleton `keys` (len(text) if none)."""
    dec = json.JSONDecoder()
    i = _WS.match(text, 0).end()
    if text[i:i + 1] != "{":
        return i
    i += 1
    for n, k in enumerate(keys):
        i = _WS.match(text, i).end()
        want = json.dumps(k)
        if not text.startswith(want, i):
            return i
        i = _WS.match(text, i + len(want)).end()
        if text[i:i + 1] != ":":
            return i
        i = _WS.match(text, i + 1).end()
        try:
            _, j = dec.raw_decode(text, i)
        except ValueError:
            return i
        i = _WS.match(text, j).end()
        if text[i:i + 1] != ("," if n < len(keys) - 1 else "}"):
            return i
        i += 1
    return len(text) if not text[i:].strip() else i


def _strict_json_object(text: str) -> Optional[Dict[str, Any]]:
    def _no_dupes(pairs):
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("duplicate key")
            out[k] = v
        return out

    try:
        obj = json.loads(text.strip(), object_pairs_hook=_no_dupes)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


RAW_MULE_PASS_TARGET = 0.90


def raw_mule_pass(text: str, validator: Any) -> bool:
    """MuleValidator on the RAW completion: no <think> / markdown-fence stripping, no balanced-{...} extraction."""
    try:
        return bool(validator.validate_raw(text or "")[0])
    except Exception:
        return False


REMEDIATION_ACTIONS = ("patch_rig", "apply_guard")


def expects_remediation(row: Dict[str, Any], ref: Optional[Dict[str, Any]]) -> bool:
    """True when the row's prompt is a mule.shop_ticket/v1 and its reference is a remediation record (not a Mule slot block)."""
    if isinstance(ref, dict) and ref.get("action") in REMEDIATION_ACTIONS:
        return True
    return str(row.get("prompt_schema") or "") == "mule.shop_ticket/v1" and isinstance(ref, dict) and "frame_id" not in ref


def raw_remediation_pass(text: str) -> bool:
    """Raw, unstripped output is exactly one valid remediation JSON object: it starts with `{` (surrounding whitespace aside),
    carries no <think> tag or markdown fence anywhere, parses as a single object with no duplicate keys or trailing text,
    and has the required remediation fields (patch_rig: op + target + code | apply_guard: tool/trap_id + code + rule)."""
    if not isinstance(text, str):
        return False
    body = text.strip()
    if not body.startswith("{") or "```" in body or re.search(r"</?think>", body, re.I):
        return False
    obj = _strict_json_object(body)
    if obj is None:
        return False
    action = obj.get("action")
    if action not in REMEDIATION_ACTIONS or not isinstance(obj.get("code"), str) or not obj["code"]:
        return False
    def _s(k: str) -> bool:
        return isinstance(obj.get(k), str) and bool(obj[k].strip())
    if action == "patch_rig":
        return _s("op") and _s("target")
    return (_s("tool") or _s("trap_id")) and _s("rule")


_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S | re.I)
_SEMANTIC_KEYS = ("action", "op", "code", "tool", "trap_id", "target", "gate")
_LOCUS_KEYS = ("entity_or_bone", "target_file", "node_ip")


def _balanced_objects(text: str):
    """Yield every top-level balanced {...} substring (string/escape aware), left to right."""
    i, n = 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth, j, in_str, esc = 0, i, False, False
        while j < n:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    yield text[i:j + 1]
                    break
            j += 1
        i = j + 1 if depth == 0 else i + 1


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Strip <think> blocks and markdown fences, then return the first balanced {...} that decodes to a dict."""
    cleaned = _FENCE.sub("", _THINK.sub("", text or ""))
    for chunk in _balanced_objects(cleaned):
        obj = _strict_json_object(chunk)  # rejects duplicate keys
        if obj is not None:
            return obj
    return None


def _norm(v: Any) -> Any:
    return re.sub(r"\s+", " ", v.strip()).lower() if isinstance(v, str) else v


COPLANAR_PATCH_OPS = frozenset({"translate", "offset_coplanar_face"})


def _is_coplanar_code(v: Any) -> bool:
    return isinstance(v, str) and map_spatial_fault_code(v.strip()) == "COPLANAR_Z_FIGHT"


def _is_viewport_code(v: Any) -> bool:
    return isinstance(v, str) and map_spatial_fault_code(v.strip()) == "VIEWPORT_BOUNDS_CLIP"


# Patch ops that realise the SAME geometric fix for one unified spatial fault. Two vocabularies exist: the bus's own
# ticket.build_remediation (clamp_uv_bounds / snap_to_parent / reparent_bone) and the export_bench training patches
# (spatial_remediation: clamp_into_bounds / reattach_bone). A valid fix in either vocabulary must grade the same.
SPATIAL_PATCH_OP_FAMILIES: Dict[str, frozenset] = {
    "COPLANAR_Z_FIGHT": COPLANAR_PATCH_OPS,
    "AABB_INTERSECTION": frozenset({"translate"}),
    "VIEWPORT_BOUNDS_CLIP": frozenset({"clamp_into_bounds", "clamp_uv_bounds"}),
    "DETACHED_HIERARCHY": frozenset({"reattach_bone", "snap_to_parent", "reparent_bone"}),
}
# Engine codes that are not in UNIFIED_SPATIAL_CODES but are the same fault family as one.
_SPATIAL_CODE_ALIASES = {"HIERARCHY_CYCLE_OR_ORPHAN": "DETACHED_HIERARCHY"}


def _spatial_family_code(v: Any) -> str:
    """Unified spatial code a (raw or unified) fault code folds onto, '' when it is not a spatial fault."""
    if not isinstance(v, str) or not v.strip():
        return ""
    raw = v.strip().upper()
    if raw in _SPATIAL_CODE_ALIASES:
        return _SPATIAL_CODE_ALIASES[raw]
    mapped = map_spatial_fault_code(v.strip())
    return mapped if mapped in SPATIAL_PATCH_OP_FAMILIES else ""


def _semantic_equal(key: str, got: Any, want: Any, obj: Dict[str, Any], ref: Dict[str, Any]) -> bool:
    """Normalized field compare. Spatial faults fold onto their unified code (Z_FIGHTING -> COPLANAR_Z_FIGHT,
    SCALE_BOUND_FAIL -> VIEWPORT_BOUNDS_CLIP, HIERARCHY_CYCLE_OR_ORPHAN -> DETACHED_HIERARCHY) and the ops in
    SPATIAL_PATCH_OP_FAMILIES are interchangeable inside one code (same fix, different patch vocabulary)."""
    if _norm(got) == _norm(want):
        return True
    if key == "code":
        fam = _spatial_family_code(got)
        return bool(fam) and fam == _spatial_family_code(want)
    if key == "op":
        fam = _spatial_family_code(obj.get("code"))
        if not fam or fam != _spatial_family_code(ref.get("code")):
            return False
        ops = SPATIAL_PATCH_OP_FAMILIES[fam]
        return _norm(got) in ops and _norm(want) in ops
    return False


def score_text_generation(row: Dict[str, Any], text: str, validator: Any = None,
                          pieces: Optional[List[str]] = None) -> Dict[str, Any]:
    """Deterministic gate for one generation: exact one-line JSON object, reference key order, reference
    semantic fields (action/op/code/tool/trap_id/target), and MuleValidator when it accepts the reference."""
    ref_text = str(row.get("chosen") or row.get("expected") or "")
    ref = _strict_json_object(ref_text)
    out_len = max(1, len(text))
    if ref is None:  # free-text reference (canary style): normalized containment; no Mule block expected -> raw_mule_ok None
        ok = bool(ref_text) and ref_text.strip().lower() in _THINK.sub("", text).strip().lower()
        return {"ok": ok, "valid_chars": out_len if ok else 0, "total_chars": out_len, "raw_mule_ok": None,
                "forced_tokens": 0, "total_tokens": 0}
    keys = list(ref.keys())
    valid = _valid_prefix_len(text, keys)  # strict-skeleton share, kept only for the gbnf_forced_token_rate metric
    obj = extract_json_object(text)
    ok = obj is not None
    if ok:  # gate / semantic fields: normalized compare, no key-order / one-line / exact-string requirement
        ok = all(_semantic_equal(k, obj.get(k), ref[k], obj, ref) for k in _SEMANTIC_KEYS if k in ref)
    if ok and isinstance(ref.get("locus"), dict):  # locus checks
        got = obj.get("locus") if isinstance(obj.get("locus"), dict) else {}
        ok = all(_norm(got.get(k)) == _norm(ref["locus"][k]) for k in _LOCUS_KEYS if k in ref["locus"])
    if ok and validator is not None:
        try:
            if validator.validate_raw(ref_text)[0]:  # oracle: the reference is bus-valid, so the output must be too
                ok = bool(validator.validate_raw(json.dumps(obj, separators=(",", ":")))[0])
        except Exception:
            ok = False
    if expects_remediation(row, ref):  # mule.shop_ticket/v1 remediation prompt: raw output must itself be the patch JSON
        raw_ok = raw_remediation_pass(text)
    else:
        raw_ok = raw_mule_pass(text, validator) if validator is not None else None  # legacy Mule slot block rows only
    forced_tokens, total_tokens = grammar_forced_tokens(pieces if pieces is not None else pseudo_tokens(text), keys)
    return {"ok": bool(ok), "valid_chars": min(valid, out_len), "total_chars": out_len, "raw_mule_ok": raw_ok,
            "forced_tokens": forced_tokens, "total_tokens": total_tokens}



class _SkeletonGrammar:
    """Character acceptor for the one-line grammar `{"k1": <value>, "k2": <value>, ...}` (reference key order).

    step(ch) -> True when a grammar-constrained sampler would have allowed `ch`, False when it would have masked it.
    After a violation the machine resynchronises the way a sampler does: a forced structural character (closing quote,
    colon, comma, brace) is inserted and the offending character retried; a wrong character inside a key is replaced by
    the key's own character. Prose before the opening brace is simply dropped. Values are checked structurally only
    (strings, brackets), the slot rules are not part of this skeleton.
    """

    def __init__(self, keys: List[str]):
        self.keys = list(keys)
        self.n = 0
        self.state = "open"
        self.kpos = 0
        self._reset_value()

    def _reset_value(self) -> None:
        self.depth = 0
        self.in_str = False
        self.esc = False
        self.seen = False

    def _after_value(self) -> None:
        self.state = "after"

    def step(self, ch: str, _retry: bool = True) -> bool:
        st = self.state
        if st == "done":
            return ch == " "
        if st == "open":
            if ch == "{":
                self.state = "key_q"
                return True
            return False  # prose, fences and spaces are masked until the opening brace
        if st == "key_q":
            if ch == " ":
                return True
            if ch == '"':
                self.state, self.kpos = "key", 0
                return True
            self.state, self.kpos = "key", 0  # forced opening quote
            if _retry:
                self.step(ch, False)
            return False
        if st == "key":
            key = self.keys[self.n] if self.n < len(self.keys) else ""
            if self.kpos < len(key):
                want = key[self.kpos]
                self.kpos += 1  # a wrong character is replaced by the key's own character
                return ch == want
            if ch == '"':
                self.state = "colon"
                return True
            if ch not in ":,}{[":
                return False  # extra characters of an over-long key are masked until its closing quote
            self.state = "colon"  # structural character: the grammar inserts the closing quote, then the char is retried
            if _retry:
                self.step(ch, False)
            return False
        if st == "colon":
            if ch == " ":
                return True
            if ch == ":":
                self.state = "value"
                self._reset_value()
                return True
            self.state = "value"
            self._reset_value()
            if _retry:
                self.step(ch, False)
            return False
        if st == "value":
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif ch == "\\":
                    self.esc = True
                elif ch == '"':
                    self.in_str = False
                    if self.depth == 0:
                        self._after_value()
                return ch != "\n"
            if not self.seen:
                if ch == " ":
                    return True
                if ch in ",}]":
                    return False  # a value is mandatory; masked
                self.seen = True
            if ch == '"':
                self.in_str = True
                return True
            if ch in "{[":
                self.depth += 1
                return True
            if ch in "}]" and self.depth > 0:
                self.depth -= 1
                if self.depth == 0:
                    self._after_value()
                return True
            if self.depth == 0 and ch in ",}":  # scalar value ends at its terminator
                self._after_value()
                return self.step(ch, False)
            return ch != "\n"
        # after a value: ',' (more keys) or '}' (last key)
        last = self.n >= len(self.keys) - 1
        want = "}" if last else ","
        if ch == " ":
            return True
        if ch == want:
            if last:
                self.state = "done"
            else:
                self.n += 1
                self.state = "key_q"
            return True
        if last:
            self.state = "done"
        else:
            self.n += 1
            self.state = "key_q"
        if _retry:
            self.step(ch, False)
        return False


def grammar_forced_tokens(pieces: List[str], keys: List[str]) -> Tuple[int, int]:
    """(forced, total): tokens containing at least one character the constrained grammar would have masked.

    Unlike a static key-skeleton character ratio, a single early slip does not make the rest of the completion
    count as forced: the grammar resynchronises after each violation (see _SkeletonGrammar)."""
    g = _SkeletonGrammar(keys)
    forced = 0
    for piece in pieces:
        bad = False
        for ch in piece:
            if not g.step(ch):
                bad = True
        forced += int(bad)
    return forced, len(pieces)


_PSEUDO_TOKEN = re.compile(r"\w+|\s|[^\w\s]")


def pseudo_tokens(text: str) -> List[str]:
    """Tokenizer-free fallback pieces (words / single punctuation / single whitespace)."""
    return _PSEUDO_TOKEN.findall(text or "")


HOLDOUT_SYSTEM = REMEDIATION_SYSTEM  # one prompt for training, eval and live inference (see ticket_prompt.py)
_ticket_for_row = ticket_for_row


def build_ticket_holdout_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Holdout row whose prompt is the active mule.shop_ticket/v1 schema; `chosen` stays the PURE_STEEL answer."""
    ticket = ticket_for_row(row)
    chosen = str(row.get("chosen") or "")
    return {
        "id": row["id"], "tool_name": row.get("tool_name"), "error_code": row.get("error_code"),
        "gate": row.get("gate"), "layer": row.get("layer") or "L2_GATE", "prompt_schema": ticket["schema"],
        "chosen": chosen, "qwen_chatml": chatml_with_answer(ticket, chosen),
    }


def _holdout_spatial_code(row: Dict[str, Any]) -> str:
    chosen = _strict_json_object(str(row.get("chosen") or "")) or {}
    return map_spatial_fault_code(str(chosen.get("code") or row.get("error_code") or ""), str(row.get("gate") or ""))


def refresh_holdout(
    sft_path: Path,
    holdout_path: Path,
    *,
    ratio: float = 0.15,
    min_per_layer: int = 3,
    min_viewport: int = 3,
) -> List[Dict[str, Any]]:
    """Rebuild data/eval_holdout.jsonl from the current PURE_STEEL SFT trajectories.

    Stratified across L1_SYNTAX / L2_GATE / L3_VISUAL (>= min_per_layer each when available) and guaranteed to
    carry VIEWPORT_BOUNDS_CLIP trajectories; every row is re-rendered as a mule.shop_ticket/v1 prompt. Selection is
    deterministic (sorted by a hash of the id). Rows of the previous holdout keep `round1_clean: true`: Round 1
    never trained on them, so Round 1 scores on the other rows are optimistic (Round 2 excludes all of them).
    """
    rows = [json.loads(l) for l in sft_path.read_text(encoding="utf-8").splitlines() if l.strip()] if sft_path.is_file() else []
    rows = [r for r in rows if r.get("id") and r.get("chosen")]
    old_ids: set = set()
    if holdout_path.is_file():
        old_ids = {json.loads(l).get("id") for l in holdout_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    def _order(r: Dict[str, Any]) -> Any:
        return (r["id"] not in old_ids, hashlib.sha256(str(r["id"]).encode()).hexdigest())

    picked: Dict[str, Dict[str, Any]] = {}
    by_layer: Dict[str, List[Dict[str, Any]]] = {}
    for r in sorted(rows, key=_order):
        by_layer.setdefault(str(r.get("layer") or "L2_GATE"), []).append(r)
    for layer in LAYERS:
        items = by_layer.get(layer, [])
        k = min(len(items), max(min_per_layer, int(round(len(items) * ratio))))
        for r in items[:k]:
            picked[r["id"]] = r
    vp = [r for r in sorted(rows, key=_order) if _holdout_spatial_code(r) == "VIEWPORT_BOUNDS_CLIP"]
    for r in vp:
        if sum(1 for p in picked.values() if _holdout_spatial_code(p) == "VIEWPORT_BOUNDS_CLIP") >= min_viewport:
            break
        picked.setdefault(r["id"], r)

    out = []
    for r in sorted(picked.values(), key=lambda x: (str(x.get("layer")), str(x["id"]))):
        h = build_ticket_holdout_row(r)
        h["round1_clean"] = r["id"] in old_ids
        out.append(h)
    holdout_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + ("\n" if out else ""),
                            encoding="utf-8", newline="\n")
    return out

HOLDOUT_PLAN = {"L1_SYNTAX": 12, "L2_GATE": 14, "L3_OTHER": 6,
                "AABB_INTERSECTION": 8, "COPLANAR_Z_FIGHT": 8, "VIEWPORT_BOUNDS_CLIP": 8, "DETACHED_HIERARCHY": 8}  # = 64
_HOLDOUT_OTHER_L3 = ("MIRROR_INFLATE_TRAP", "PIVOT_SOCKET_DETACH")  # L3 codes outside the 4 unified spatial ones


def _h(key: str) -> str:
    return hashlib.sha256(str(key).encode()).hexdigest()


def spatial_remediation(code: str, target: str) -> str:
    """Reference PURE_STEEL answer (one-line JSON) for a spatial / L3 counterfactual ticket."""
    if code == "COPLANAR_Z_FIGHT":
        obj = {"action": "patch_rig", "op": "translate", "target": target, "code": code,
               "delta": [0.004, 0.0, 0.0], "min_separation_px": 0.002}
    elif code == "VIEWPORT_BOUNDS_CLIP":
        obj = {"action": "patch_rig", "op": "clamp_into_bounds", "target": target, "code": code}
    elif code == "AABB_INTERSECTION":
        obj = {"action": "patch_rig", "op": "translate", "target": target, "code": code, "min_clearance_px": 0.0}
    elif code == "DETACHED_HIERARCHY":
        obj = {"action": "patch_rig", "op": "reattach_bone", "target": target, "code": code}
    elif code == "UV_BLEED_OVERLAP":
        obj = {"action": "patch_rig", "op": "pack_uv_islands", "target": target, "code": code, "margin_px": 1}
    elif code == "PIVOT_SOCKET_DETACH":
        obj = {"action": "patch_rig", "op": "snap_pivot_to_parent", "target": target, "code": code}
    else:  # MIRROR_INFLATE_TRAP
        obj = {"action": "patch_rig", "op": "clear_mirror_inflate", "target": target, "code": code}
    return json.dumps(obj, ensure_ascii=False)


def _synthetic_l1_rows(n: int, taken_ids: set) -> List[Dict[str, Any]]:
    """L1_SYNTAX / H_PARAM trajectories for contract violations, built from the forge-2 op schemas (read only).

    The rule text is the real jsonschema message for a deliberately invalid frame (unexpected property, missing required
    property, wrong type), in the same shape the live H_PARAM trajectories use. Marked synthetic=True."""
    if n <= 0:
        return []
    import jsonschema

    sdir = REPO_ROOT.parent / "bedrock-forge-2" / "schemas" / "studio_ops"
    out: List[Dict[str, Any]] = []
    for sp in sorted(sdir.glob("*.schema.json"), key=lambda q: _h(q.name)):
        try:
            doc = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        schema = doc.get("inputs") if isinstance(doc.get("inputs"), dict) else doc
        op = sp.name[: -len(".schema.json")]
        props = schema.get("properties") or {}
        required = list(schema.get("required") or [])
        valid: Dict[str, Any] = {}
        variants: List[Tuple[str, Dict[str, Any]]] = [("extra", {"description": "x"})]
        if required:
            variants.append(("missing", {}))
        for k, v in props.items():
            if isinstance(v, dict) and v.get("type") in ("string", "integer", "number") and k in required:
                variants.append(("type", {k: ["wrong"]}))
                break
        kind, frame = variants[int(_h(op)[:4], 16) % len(variants)]
        if kind == "missing":
            frame = {k: _example_for(props.get(k, {})) for k in required[1:]}
        else:
            frame = {**{k: _example_for(props.get(k, {})) for k in required}, **frame}
        errs = sorted(jsonschema.Draft202012Validator(schema).iter_errors(frame), key=lambda e: list(e.path))
        if not errs:
            continue
        e = errs[0]
        where = "/".join(str(x) for x in e.path) or "<root>"
        tool = f"mcp_tool_contracts:forge2-op-{op}"
        rid = f"synth-l1-{_h(op + kind)[:12]}"
        if rid in taken_ids:
            continue
        chosen = {"action": "apply_guard", "tool": tool, "code": "H_PARAM",
                  "rule": f"Avoid {tool} (H_PARAM) trap: H_PARAM: {where}: {e.message}"[:300]}
        out.append({"id": rid, "tool_name": tool, "error_code": "H_PARAM", "gate": "H_PARAM", "layer": "L1_SYNTAX",
                    "chosen": json.dumps(chosen, ensure_ascii=False), "synthetic": True})
        if len(out) >= n:
            break
    return out


def _example_for(prop: Dict[str, Any]) -> Any:
    t = prop.get("type") if isinstance(prop, dict) else None
    if isinstance(t, list):  # union type: first non-null member
        t = next((x for x in t if x != "null"), None)
    if isinstance(prop, dict) and prop.get("enum"):
        return prop["enum"][0]
    return {"string": "x", "integer": 1, "number": 1.0, "boolean": True, "array": [], "object": {}}.get(t, "x")


def rebuild_holdout64(
    *,
    holdout_path: Optional[Path] = None,
    sft_path: Optional[Path] = None,
    dpo_gates_path: Optional[Path] = None,
    db_path: Path = RAG2_DB_PATH,
    projects_root: Optional[Path] = None,
    write: bool = True,
) -> Dict[str, Any]:
    """Rebuild data/eval_holdout.jsonl as 64 stratified rows (HOLDOUT_PLAN) and keep them out of every training pool.

    L1_SYNTAX 12 | L2_GATE 14 | other L3_VISUAL 6 | 8 each for AABB_INTERSECTION, COPLANAR_Z_FIGHT, VIEWPORT_BOUNDS_CLIP,
    DETACHED_HIERARCHY. Real PURE_STEEL trajectories (the previous holdout rows first) fill L1 / L2; L1 is topped up with
    synthetic H_PARAM rows when the real pool is short. The spatial and other-L3 rows are cut from whole held-out rigs
    (`source_model`): every counterfactual of such a rig is removed from the DPO pool and the rig is skipped by
    mutate_spatial, so no sibling mutation of a held-out rig can leak into training. Selection is hash-deterministic."""
    from mule_protocol import mutate_spatial as MS

    hpath = holdout_path or (REPO_ROOT / "data" / "eval_holdout.jsonl")
    spath = sft_path or (REPO_ROOT / "data" / "pure_steel_sft.jsonl")
    dpath = dpo_gates_path or (REPO_ROOT / "data" / "pure_steel_dpo_gates.jsonl")

    def _read(path: Path) -> List[Dict[str, Any]]:
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []

    old = _read(hpath)
    old_ids = {r.get("id") for r in old}
    sft = [r for r in _read(spath) if r.get("id") and r.get("chosen")]
    real_pool: Dict[str, Dict[str, Any]] = {}
    for r in old:  # previous holdout rows are re-used verbatim (their ids are already excluded from training)
        if r.get("id") and r.get("chosen") and r.get("layer") in ("L1_SYNTAX", "L2_GATE"):
            real_pool[r["id"]] = {**r, "round1_clean": True}
    for r in sft:
        real_pool.setdefault(r["id"], r)

    picked: List[Dict[str, Any]] = []
    taken: set = set()

    def _take(layer: str, n: int) -> int:
        rows = [r for r in real_pool.values() if (r.get("layer") or "L2_GATE") == layer and r["id"] not in taken]
        rows.sort(key=lambda r: (r["id"] not in old_ids, _h(r["id"])))
        by_code: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_code.setdefault(str(r.get("error_code")), []).append(r)
        order = sorted(by_code)
        got = 0
        while got < n and any(by_code.values()):
            for c in order:
                if by_code[c] and got < n:
                    r = by_code[c].pop(0)
                    taken.add(r["id"])
                    picked.append(r if "qwen_chatml" in r else {**build_ticket_holdout_row(r), "round1_clean": False})
                    got += 1
        return got

    have_l1 = _take("L1_SYNTAX", HOLDOUT_PLAN["L1_SYNTAX"])
    synth = _synthetic_l1_rows(HOLDOUT_PLAN["L1_SYNTAX"] - have_l1, taken)
    for r in synth:
        taken.add(r["id"])
        picked.append({**build_ticket_holdout_row(r), "round1_clean": False, "synthetic": True})
    _take("L2_GATE", HOLDOUT_PLAN["L2_GATE"])

    # spatial + other-L3: cut from whole held-out rigs
    models = sorted(MS.discover_models(db_path, projects_root), key=lambda nm: _h(nm[0]))
    need = dict(HOLDOUT_PLAN)
    held_models: List[str] = []
    spatial_rows: Dict[str, List[Dict[str, Any]]] = {c: [] for c in HOLDOUT_PLAN if c not in ("L1_SYNTAX", "L2_GATE", "L3_OTHER")}
    other_rows: List[Dict[str, Any]] = []
    for name, model in models:
        recs = MS.generate_mutations_for_geo(model, target_file=name)
        if not recs:
            continue
        held_models.append(name)
        for rec in recs:
            code = str(rec["error_code"])
            if code in spatial_rows:
                spatial_rows[code].append(rec)
            elif code in _HOLDOUT_OTHER_L3:
                other_rows.append(rec)
        done = all(len(spatial_rows[c]) >= need[c] for c in spatial_rows) and len(other_rows) >= need["L3_OTHER"]
        if done:
            break

    def _spread(recs: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
        recs = sorted(recs, key=lambda r: _h(r["id"]))
        out, seen_tag = [], set()
        for r in recs:  # prefer distinct mutation tags, then fill
            tag = str((r.get("shop_ticket") or {}).get("locus", {}).get("measured", {}).get("mutation", "")).split("@")[0]
            if tag not in seen_tag:
                seen_tag.add(tag)
                out.append(r)
        out += [r for r in recs if r not in out]
        return out[:n]

    def _row_from(rec: Dict[str, Any]) -> Dict[str, Any]:
        code = str(rec["error_code"])
        target = MS_target(rec)
        h = build_ticket_holdout_row({
            "id": rec["id"], "tool_name": "model_validate", "error_code": code, "gate": "mutate_spatial",
            "layer": "L3_VISUAL", "shop_ticket": rec["shop_ticket"], "chosen": spatial_remediation(code, target)})
        h["source_model"] = target
        h["round1_clean"] = False
        return h

    def MS_target(rec: Dict[str, Any]) -> str:
        return str(rec["shop_ticket"]["locus"]["target_file"])

    for code, recs in spatial_rows.items():
        picked.extend(_row_from(r) for r in _spread(recs, HOLDOUT_PLAN[code]))
    picked.extend(_row_from(r) for r in _spread(other_rows, HOLDOUT_PLAN["L3_OTHER"]))

    # real old L3 rows (UV_BLEED / Z_FIGHTING from issue_hunter) are not kept: the 64 are one consistent, rig-isolated set
    picked.sort(key=lambda x: (str(x.get("layer")), str(x.get("error_code")), str(x["id"])))
    strata: Dict[str, int] = {}
    for r in picked:
        key = r["layer"] if r["layer"] != "L3_VISUAL" else (_holdout_spatial_code(r) if _holdout_spatial_code(r) in spatial_rows else "L3_OTHER")
        strata[key] = strata.get(key, 0) + 1

    removed = 0
    if write:
        hpath.parent.mkdir(parents=True, exist_ok=True)
        hpath.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in picked) + "\n", encoding="utf-8", newline="\n")
        held_set = set(held_models)
        held_ids = {r["id"] for r in picked}
        # strip every counterfactual of a held-out rig and every held-out id from all three training pools
        for pool in (dpath, spath, dpath.with_name("pure_steel_dpo_syntax.jsonl") if dpo_gates_path is None else dpath.with_name("_none_")):
            if not pool.is_file():
                continue
            keep = []
            for ln in pool.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("id") in held_ids or (rec.get("source") == "counterfactual_mutator" and MS_target(rec) in held_set):
                    removed += 1
                    continue
                keep.append(ln)
            pool.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8", newline="\n")
    return {"ok": True, "holdout_path": str(hpath), "count": len(picked), "strata": strata,
            "target": HOLDOUT_TARGET, "held_out_models": held_models, "training_rows_removed": removed,
            "synthetic_l1": sum(1 for r in picked if r.get("synthetic")),
            "reused_previous_rows": sum(1 for r in picked if r["id"] in old_ids)}


def _chatml_prompt(row: Dict[str, Any]) -> str:
    full = str(row.get("qwen_chatml") or "")
    marker = "<|im_start|>assistant\n"
    if marker in full:
        return full[: full.rindex(marker) + len(marker)]
    return full


BASE_MODEL_LABEL = "base_model"
PROD_PLACEHOLDERS = ("", "current_prod_adapter")


def _registry_promoted(registry_path: Path, adapter_dir: Path) -> Optional[bool]:
    """promoted flag of the active_models.json entry whose adapter path ends with adapter_dir's name; None = unknown."""
    try:
        doc = json.loads(Path(registry_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    name = Path(adapter_dir).name.lower()
    for entry in (doc.values() if isinstance(doc, dict) else []):
        if isinstance(entry, dict) and Path(str(entry.get("adapter", "")).replace("\\", "/")).name.lower() == name:
            return bool(entry.get("promoted"))
    return None


def _registry_baseline(registry_path: Path, cand_p: Path) -> str:
    """Promoted registry adapter the candidate descends from (its directory name is a prefix of the candidate's, e.g.
    `qwen-forge-v1` for `qwen-forge-v1-rejected-20261216`), used when no `<cand>-prev` snapshot exists. base_model otherwise."""
    try:
        doc = json.loads(Path(registry_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return BASE_MODEL_LABEL
    cname = cand_p.name.lower()
    for entry in (doc.values() if isinstance(doc, dict) else []):
        if not (isinstance(entry, dict) and entry.get("promoted") and entry.get("adapter")):
            continue
        ad = Path(str(entry["adapter"]).replace("\\", "/"))
        if ad.name.lower() != cname and cname.startswith(ad.name.lower() + "-"):
            ad = ad if ad.is_absolute() else REPO_ROOT / ad
            if (ad / "adapter_model.safetensors").is_file() and ad.resolve() != cand_p.resolve():
                return str(ad)
    return BASE_MODEL_LABEL


def resolve_prod_adapter(prod: str, cand: str, registry_path: Optional[Path] = None) -> str:
    """Label of the adapter the candidate is compared against.

    An explicit prod directory that is not the candidate wins. Otherwise the previous promoted snapshot
    `<cand>-prev` (written by smelt.ps1 before training overwrites the candidate directory) is used, but only when
    it exists with weights AND the registry does not say the adapter is unpromoted. With no usable snapshot the
    candidate is compared against base_model (Stage B's behaviour), never against itself.
    """
    cand_p = Path(cand)
    if prod not in PROD_PLACEHOLDERS and prod != BASE_MODEL_LABEL:
        pp = Path(prod)
        if pp.is_dir() and pp.resolve() != cand_p.resolve():
            return str(prod)
        return BASE_MODEL_LABEL
    if prod == BASE_MODEL_LABEL:
        return BASE_MODEL_LABEL
    prev = cand_p.with_name(cand_p.name + "-prev")
    reg = Path(registry_path) if registry_path else (REPO_ROOT / "data" / "active_models.json")
    if not (prev / "adapter_model.safetensors").is_file():
        return _registry_baseline(reg, cand_p)
    if _registry_promoted(reg, cand_p) is False:
        return BASE_MODEL_LABEL
    return str(prev)


class TextAdapterRunner:
    """Loads the base model + trained LoRA once (4-bit, Unsloth) and answers predict(label, row).

    label == cand adapter -> adapter enabled; any other label -> base model (adapter disabled), or the prod
    adapter when it is a real directory. Tracks the cand gbnf_forced_token_rate estimate: the share of
    generated characters at/after the first break of the reference key skeleton (what a grammar would rewrite).
    """

    def __init__(self, cand_dir: str, prod_dir: str = "", *, max_new_tokens: int = 1024, max_seq_length: int = 2048):
        import unsloth  # noqa: F401  (must precede transformers)
        from unsloth import FastLanguageModel
        from mule.validator import MuleValidator

        self.cand = str(cand_dir)
        self.prod = str(prod_dir)
        self.max_new_tokens = max_new_tokens
        self.model, self.tok = FastLanguageModel.from_pretrained(
            model_name=self.cand, max_seq_length=max_seq_length, load_in_4bit=True, dtype=None
        )
        self._has_prod = bool(prod_dir) and Path(prod_dir).is_dir()
        if self._has_prod:
            self.model.load_adapter(prod_dir, adapter_name="prod")
            self.model.set_adapter("default")
        FastLanguageModel.for_inference(self.model)
        self.validator = MuleValidator()
        self._forced_chars = 0
        self._raw_ok = 0
        self._forced_tokens = 0
        self._total_tokens = 0
        self._pieces: List[str] = []
        self._raw_n = 0
        self._total_chars = 0
        self.generations = 0

    def _generate(self, prompt: str) -> str:
        import torch

        inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True,
                pad_token_id=self.tok.eos_token_id,
            )
        new_ids = out[0][inputs["input_ids"].shape[1]:]
        self._pieces = [self.tok.decode([int(i)], skip_special_tokens=True) for i in new_ids]
        self._pieces = [p for p in self._pieces if p != ""]  # special tokens (EOS / pad) decode to ""
        return self.tok.decode(new_ids, skip_special_tokens=True)

    def predict(self, adapter_label: str, row: Dict[str, Any]) -> bool:
        if "qwen_chatml" in row:
            prompt = _chatml_prompt(row)
        else:  # canary row: plain user question through the chat template
            prompt = self.tok.apply_chat_template(
                [{"role": "user", "content": str(row.get("prompt", ""))}], tokenize=False, add_generation_prompt=True
            )
        is_cand = str(adapter_label) == self.cand
        if is_cand:
            text = self._generate(prompt)
        elif self._has_prod and str(adapter_label) == self.prod:
            self.model.set_adapter("prod")
            try:
                text = self._generate(prompt)
            finally:
                self.model.set_adapter("default")
        else:
            with self.model.disable_adapter():
                text = self._generate(prompt)
        res = score_text_generation(row, text, self.validator, pieces=getattr(self, "_pieces", None))
        if is_cand:
            if res.get("raw_mule_ok") is not None:  # holdout / canary rows with a Mule-block reference
                self._raw_n += 1
                self._raw_ok += int(bool(res["raw_mule_ok"]))
            self.generations += 1
            self._total_tokens += res["total_tokens"]
            self._forced_tokens += res["forced_tokens"]
        return res["ok"]

    def raw_mule_pass_rate(self) -> Optional[float]:
        return round(self._raw_ok / self._raw_n, 4) if self._raw_n else None

    def forced_rate(self) -> float:
        from mule.constrain import compute_gbnf_forced_token_rate

        return compute_gbnf_forced_token_rate(self._forced_tokens, self._total_tokens)

    def close(self) -> None:
        self.model = None
        self.tok = None
        _free_cuda()


def _neutral_spec_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    text = ""
    for m in row.get("messages", []):
        if m.get("role") == "user":
            text = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
            break
    spec: Dict[str, Any] = {"stem": Path(str(row.get("image", ""))).stem}
    for key, rx in _NEUTRAL_RX.items():
        hit = re.search(rx, text)
        if hit:
            spec[key] = int(hit.group(1)) if hit.group(1).isdigit() else hit.group(1)
    return spec


def _first_json_object(text: str) -> Dict[str, Any]:
    start = text.find("{")
    if start < 0:
        return {}
    try:
        obj, _ = json.JSONDecoder().raw_decode(text, start)
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


class VisionAdapterRunner:
    """Gemma vision adapter in 4-bit; answers the blind 2x2 SoM prompt (image + neutral spec only)."""

    def __init__(self, adapter_dir: str, *, max_new_tokens: int = 200):
        import unsloth  # noqa: F401
        from unsloth import FastVisionModel

        self.max_new_tokens = max_new_tokens
        self.stats = {True: {"n": 0, "ok": 0}, False: {"n": 0, "ok": 0}}
        self.samples: Dict[bool, List[str]] = {True: [], False: []}
        self.model, self.tok = FastVisionModel.from_pretrained(str(adapter_dir), load_in_4bit=True)
        FastVisionModel.for_inference(self.model)

    def predict(self, row: Dict[str, Any], *, adapter: bool = True) -> Dict[str, Any]:
        import torch
        from PIL import Image

        spec = row.get("neutral_spec") or _neutral_spec_from_row(row)
        blind = build_blind_vision_prompt(str(row["image"]), spec, row.get("legend"), row.get("view") or "sheet")
        prompt = vision_prompt_text(blind)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        chat = self.tok.apply_chat_template(messages, add_generation_prompt=True)
        image = Image.open(blind["image"]).convert("RGB")
        inputs = self.tok(image, chat, add_special_tokens=False, return_tensors="pt").to("cuda")

        def _gen() -> str:
            with torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True)
            return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        if adapter:
            raw = _gen()
        else:
            with self.model.disable_adapter():
                raw = _gen()
        pred, ok = parse_vision_response(raw)
        self.stats[adapter]["n"] += 1
        self.stats[adapter]["ok"] += int(ok)
        if len(self.samples[adapter]) < 3:
            self.samples[adapter].append(raw[:300])
        return pred

    def close(self) -> None:
        self.model = None
        self.tok = None
        _free_cuda()


def run_vision_eval(rows: List[Dict[str, Any]], runner: "VisionAdapterRunner") -> Dict[str, Any]:
    """Real held-out vision eval: tuned adapter vs the same model with the adapter disabled."""
    tuned = evaluate_vision_inspector(rows, predict_fn=lambda r: runner.predict(r, adapter=True))
    base = evaluate_vision_inspector(rows, predict_fn=lambda r: runner.predict(r, adapter=False))
    approved = vision_gate(tuned["defect_code_accuracy"], base["defect_code_accuracy"], tuned["holdout_count"])
    rate = lambda a: round(runner.stats[a]["ok"] / runner.stats[a]["n"], 4) if runner.stats[a]["n"] else 0.0
    tuned["json_parse_rate"] = rate(True)
    return {**tuned, "base_json_parse_rate": rate(False), "raw_samples": runner.samples, "eval_mode": "real", "base_defect_code_accuracy": base["defect_code_accuracy"],
            "base_entity_or_bone_accuracy": base["entity_or_bone_accuracy"], "approved": approved}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Post-QLoRA Benchmark Gate (Pass@1 >= +2.0%, canary drop <= 1.5%).")
    parser.add_argument("--mode", default="text", choices=["text", "vision"])
    parser.add_argument("--prod", default="current_prod_adapter")
    parser.add_argument("--cand", default="candidate_new_adapter")
    parser.add_argument("--holdout", default="")
    parser.add_argument("--sft", default="")
    parser.add_argument("--vision-path", default="")
    parser.add_argument("--adapter", default="data/gemma4-inspector-v1", help="vision adapter dir (real vision eval)")
    parser.add_argument("--db", default="")
    parser.add_argument("--mock", action="store_true", help="offline deterministic stub (no GPU, no model load)")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--verify-gguf", default="", metavar="FILE.gguf",
                        help="GGUF vs HF-adapter parity on the holdout (--mode text|vision; --adapter / --cand = the HF adapter dir); logs adapter_eval_telemetry.")
    parser.add_argument("--mmproj", default="", help="vision projector GGUF for --verify-gguf --mode vision")
    parser.add_argument("--bootstrap-mode", default="auto", choices=["auto", "on", "off"],
                        help="auto: on when no promoted adapter exists (prod == base_model). on: also promote at overall >= 0.70, "
                             "L1_SYNTAX >= 0.95 and zero layer regression.")
    parser.add_argument("--rebuild-holdout64", action="store_true",
                        help="Rebuild data/eval_holdout.jsonl as 64 stratified rows (L1/L2/L3 + the 4 spatial codes), remove them from the training pools, and exit.")
    parser.add_argument("--refresh-holdout", action="store_true",
                        help="Rebuild data/eval_holdout.jsonl from the current PURE_STEEL SFT trajectories (shop_ticket/v1 prompts) and exit.")
    args = parser.parse_args(argv)

    if args.rebuild_holdout64:
        print(json.dumps(rebuild_holdout64(), indent=2))
        return 0

    if args.refresh_holdout:
        hp = Path(args.holdout) if args.holdout else (REPO_ROOT / "data" / "eval_holdout.jsonl")
        sp = Path(args.sft) if args.sft else (REPO_ROOT / "data" / "pure_steel_sft.jsonl")
        rows = refresh_holdout(sp, hp)
        layers: Dict[str, int] = {}
        for r in rows:
            layers[r["layer"]] = layers.get(r["layer"], 0) + 1
        print(json.dumps({"ok": True, "holdout_path": str(hp), "count": len(rows), "layers": layers,
                          "viewport_bounds_clip": sum(1 for r in rows if _holdout_spatial_code(r) == "VIEWPORT_BOUNDS_CLIP"),
                          "round1_clean": sum(1 for r in rows if r["round1_clean"])}, indent=2))
        return 0

    if args.verify_gguf:
        from mule_protocol import verify_gguf as VG

        db = Path(args.db) if args.db else None
        if args.mode == "vision":
            res = VG.verify_vision(args.verify_gguf, args.mmproj, args.adapter, db=db)
        else:
            res = VG.verify_text(args.verify_gguf, args.cand, db=db, max_new_tokens=args.max_new_tokens)
        print(json.dumps(res, indent=2, default=str))
        return 0 if res["parity"] else 2

    if args.mode == "vision":
        vpath = Path(args.vision_path) if args.vision_path else (REPO_ROOT / "data" / "pure_steel_vision_sft.jsonl")
        rows = [json.loads(l) for l in vpath.read_text(encoding="utf-8").splitlines() if l.strip()] if vpath.is_file() else []
        if args.mock:
            res = {**evaluate_vision_inspector(rows), "eval_mode": "mock", "approved": True}
        else:
            adir = Path(args.adapter)
            if not adir.is_dir():
                print(json.dumps({"ok": False, "error": f"vision adapter not found: {adir}"}, indent=2))
                return 3
            runner = VisionAdapterRunner(str(adir), max_new_tokens=min(args.max_new_tokens, 200))
            try:
                res = run_vision_eval(rows, runner)
            finally:
                runner.close()
        try:
            record_eval_telemetry(
                prod_adapter="base_model", cand_adapter=str(args.adapter), overall_pass_at_1=res["defect_code_accuracy"],
                delta_vs_prod=round(res["defect_code_accuracy"] - res.get("base_defect_code_accuracy", 0.0), 4),
                approved=bool(res["approved"]), spatial_scores={}, db_path=Path(args.db) if args.db else RAG2_DB_PATH,
                eval_mode="vision_" + res["eval_mode"], json_parse_rate=res["json_parse_rate"],
                defect_code_accuracy=res["defect_code_accuracy"], entity_or_bone_accuracy=res["entity_or_bone_accuracy"],
            )
        except Exception as exc:  # telemetry must never fail the gate
            res["telemetry_error"] = str(exc)[:200]
        print(json.dumps({k: (str(v)[:1200] if k == "raw_samples" else v) for k, v in res.items()}, indent=2, default=str))
        return 0 if res["approved"] else 2

    prod_label = resolve_prod_adapter(args.prod, args.cand)
    common = dict(
        prod_adapter=prod_label,
        cand_adapter=args.cand,
        holdout_path=Path(args.holdout) if args.holdout else None,
        sft_path=Path(args.sft) if args.sft else None,
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
        bootstrap_mode={"auto": None, "on": True, "off": False}[args.bootstrap_mode],
    )
    if args.mock:
        res = run_eval(**common)
    else:
        if not Path(args.cand).is_dir():
            print(json.dumps({"ok": False, "error": f"candidate adapter not found: {args.cand}"}, indent=2))
            return 3
        runner = TextAdapterRunner(args.cand, "" if prod_label == BASE_MODEL_LABEL else prod_label, max_new_tokens=args.max_new_tokens)
        try:
            res = run_eval(**common, predict_fn=runner.predict, forced_rate_fn=runner.forced_rate,
                           raw_rate_fn=runner.raw_mule_pass_rate, eval_mode="real")
        finally:
            runner.close()
    print(json.dumps(res, indent=2))
    return 0 if res["approved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
