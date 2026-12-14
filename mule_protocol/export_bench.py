"""Tier 3 Native Dataset Exporter using mule.prompt.build_messages & curriculum weighting.

Exports:
- data/pure_steel_sft.jsonl (Gemma 4 fold_system=True + Qwen 2.5 Coder ChatML, L1_SYNTAX <= 15% cap)
- data/pure_steel_dpo_syntax.jsonl (Layer 1: beta = 0.1)
- data/pure_steel_dpo_gates.jsonl (Layer 2: beta = 0.2)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402
from mule import load_spec  # noqa: E402
from mule.prompt import build_messages  # noqa: E402
from mule_protocol.branch_policy import CAGED_WEIGHT, load_caged_keys  # noqa: E402
from mule_protocol.eval_adapter import latest_spatial_multipliers  # noqa: E402
from mule_protocol.ticket import UNIFIED_SPATIAL_CODES, map_spatial_fault_code  # noqa: E402

SYNTAX_CODES = {"MULE", "H_PARAM", "JSON_ERROR", "FRAME", "REJECTED_BLOCK", "INVALID_SCHEMA", "L1_SLOT_SYNTAX"}

LAYER_WEIGHTS = {
    "L1_SYNTAX": 1.0,
    "L2_GATE": 2.5,
    "L3_VISUAL": 4.0,
    "L4_RUNTIME_FIXTURE": 4.0,
}
DPO_BETA_SYNTAX = 0.1
DPO_BETA_GATES = 0.2
L1_MAX_SHARE = 0.15
FLAGSHIP_WEIGHT = 2.0  # verified PURE_STEEL recoveries from the flagship add-on (Flagship #4 multi-bone rig fixes)
FLAGSHIP_REPO_MARKERS = ("air-ship-mincraft-addon",)
MAX_CURRICULUM_WEIGHT = 16.0  # ceiling on the product of layer x family x organic x caged x flagship x spatial
ROUND2_REAL_SHARE = 0.6  # Round 2 mix: 60% real PURE_STEEL / 40% counterfactual_mutator
MAX_CANARY_DRIFT = 0.015
ROUND2_WEIGHT_CAP = 3.0  # per-sample loss weight ceiling in pure_steel_round2_mix.jsonl (mean is normalized to 1.0)
ROUND2_MAX_REPEAT = 4  # priority above the cap is expressed as 2-4 deterministic repeats instead of a bigger multiplier
MIX_COLUMNS = ("id", "prompt", "chosen", "rejected", "layer", "tool_name", "error_code", "dpo_beta",
               "curriculum_weight", "weight_tags", "mix_source")


def counterfactual_key(rec: Dict[str, Any]) -> str:
    """Stable identity of a counterfactual row: ticket_id when present, else hash(prompt|chosen|rejected)."""
    tid = rec.get("ticket_id") or (rec.get("shop_ticket") or {}).get("ticket_id")
    if tid:
        return f"ticket:{tid}"
    blob = "\x1f".join(str(rec.get(k) or "") for k in ("prompt", "chosen", "rejected"))
    return "hash:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def repeat_count(weight: float) -> int:
    """1x up to the cap; above it 2..ROUND2_MAX_REPEAT copies (ceil(w / cap))."""
    if weight <= ROUND2_WEIGHT_CAP:
        return 1
    return min(ROUND2_MAX_REPEAT, max(2, math.ceil(weight / ROUND2_WEIGHT_CAP)))


def normalize_round2_weights(
    mix: List[Dict[str, Any]], *, cap: float = ROUND2_WEIGHT_CAP, seed: int = 20261214,
) -> List[Dict[str, Any]]:
    """Turn raw curriculum weights (up to 16x) into a training list with per-sample weight mean == 1.0, max <= cap.

    Records above `cap` are repeated 2-4x (deterministically, spread by a seeded shuffle) with the raw weight split
    across the copies; then weights are rescaled to mean 1.0 and clipped at `cap`, iterating until both hold.
    """
    items: List[Dict[str, Any]] = []
    for r in sorted(mix, key=lambda x: (str(x.get("mix_source")), str(x.get("id")))):
        raw = float(r.get("curriculum_weight", 1.0))
        k = repeat_count(raw)
        for i in range(k):
            items.append(dict(r, weight=raw / k, repeat_index=i, repeat_of=k))
    random.Random(seed).shuffle(items)
    if not items:
        return items
    ws = [x["weight"] for x in items]
    n = len(ws)
    for _ in range(200):
        s = sum(ws)
        ws = [min(cap, w * n / s) for w in ws]
        if abs(sum(ws) / n - 1.0) < 1e-9:
            break
    for x, w in zip(items, ws):
        x["weight"] = round(w, 6)
    return items


def infer_layer(error_code: str, gate: str = "") -> str:
    up = f"{error_code} {gate}".upper()
    if any(c in up for c in SYNTAX_CODES):
        return "L1_SYNTAX"
    if any(k in up for k in ("L4_RUNTIME", "MOVE_FIXTURE", "COLLIDE_FIXTURE", "CAMERA_FIXTURE", "SPRITE_FIXTURE", "BATTERY_B")):
        return "L4_RUNTIME_FIXTURE"
    if any(k in up for k in ("L3_VISUAL", "MODEL_VALIDATE", "VISUAL_GATE", "BATTERY_A", "Z_FIGHT", "UV")):
        return "L3_VISUAL"
    return "L2_GATE"


def compute_curriculum_weight(
    layer: str,
    *,
    ai_family: str = "",
    builder_ai_family: str = "",
    inspector_ai_family: str = "",
    error_code: str = "",
    source: str = "",
    tool_branch: str = "",
    caged_branches: Optional[set] = None,
    spatial_multipliers: Optional[Dict[str, float]] = None,
    flagship: bool = False,
) -> float:
    w = LAYER_WEIGHTS.get(layer, 2.5)
    if builder_ai_family and inspector_ai_family and builder_ai_family != inspector_ai_family:
        w *= 1.5
    if ai_family == "issue_hunter":
        w *= 1.25
    if source in ("production_addon_harvest", "organic"):
        w *= 1.5
    if caged_branches and tool_branch in caged_branches:
        w *= CAGED_WEIGHT
    if flagship:
        w *= FLAGSHIP_WEIGHT
    if spatial_multipliers and error_code:
        scode = map_spatial_fault_code(error_code)
        if scode in UNIFIED_SPATIAL_CODES:
            w *= float(spatial_multipliers.get(scode, 1.0))
    return round(min(w, MAX_CURRICULUM_WEIGHT), 4)


def is_flagship_repo(repo_path: str) -> bool:
    rp = (repo_path or "").replace("\\", "/").lower()
    return any(m in rp for m in FLAGSHIP_REPO_MARKERS)


def latest_canary_delta(db_path: Path) -> Optional[float]:
    """cand - prod canary Pass@1 of the newest adapter_eval_telemetry row (None = never measured)."""
    conn = ensure_rag2_db(db_path)
    try:
        row = conn.execute("SELECT canary_delta FROM adapter_eval_telemetry ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        conn.close()
    return float(row[0]) if row and row[0] is not None else None


def build_round2_mix(
    real: List[Dict[str, Any]],
    counterfactual: List[Dict[str, Any]],
    *,
    real_share: float = ROUND2_REAL_SHARE,
    seed: int = 20261214,
) -> List[Dict[str, Any]]:
    """Exact real_share / (1 - real_share) mix. The scarcer pool is used whole, the larger one is trimmed by
    highest curriculum_weight first (ties broken by a seeded shuffle, so the result is deterministic)."""
    def _rank(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        items = sorted(items, key=lambda r: str(r.get("id")))
        random.Random(seed).shuffle(items)
        return sorted(items, key=lambda r: -float(r.get("curriculum_weight", 1.0)))

    real_r, cf_r = _rank(real), _rank(counterfactual)
    if not real_r or not cf_r:
        return []
    ratio = (1.0 - real_share) / real_share  # counterfactual per real record
    n_real = min(len(real_r), int(len(cf_r) / ratio + 1e-9))
    n_cf = int(round(n_real * ratio))
    n_cf = min(n_cf, len(cf_r))
    if n_real < 1 or n_cf < 1:
        return []
    out = [dict(r, mix_source="real_pure_steel") for r in real_r[:n_real]]
    out += [dict(r, mix_source="counterfactual_mutator") for r in cf_r[:n_cf]]
    return out


def _format_qwen_chatml(messages: List[Dict[str, str]]) -> str:
    return "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages)


def apply_l1_cap(records: List[Dict[str, Any]], max_share: float = L1_MAX_SHARE) -> List[Dict[str, Any]]:
    """Ensure L1_SYNTAX records never exceed `max_share` (15%) of the SFT batch."""
    l1 = [r for r in records if r.get("layer") == "L1_SYNTAX"]
    non_l1 = [r for r in records if r.get("layer") != "L1_SYNTAX"]
    if not non_l1 or not l1:
        return records
    max_l1 = max(1, int((max_share / (1.0 - max_share)) * len(non_l1)))
    capped = non_l1 + l1[:max_l1]
    capped.sort(key=lambda r: float(r.get("curriculum_weight", 1.0)), reverse=True)
    return capped


def export_all(
    db_path: Path = RAG2_DB_PATH,
    out_dir: Optional[Path] = None,
    *,
    include_thought: bool = False,
    routing_path: Optional[Path] = None,
    round2_mix: bool = False,
    real_share: float = ROUND2_REAL_SHARE,
    preserve_counterfactuals: bool = True,
    reset_pool: bool = False,
) -> Dict[str, Any]:
    """Export curriculum-weighted SFT and two-tier DPO datasets.

    Q2 local_caged branches get CAGED_WEIGHT (2.0x) and flagship (air-ship-mincraft-addon) PURE_STEEL gets
    FLAGSHIP_WEIGHT (2.0x), both multiplicative and capped at MAX_CURRICULUM_WEIGHT. The flagship boost is withheld
    while the newest adapter_eval_telemetry canary_delta is below -1.5% (canary drift veto).
    With round2_mix, also writes pure_steel_round2_mix.jsonl (60% real / 40% counterfactual_mutator pairs, weights
    normalized to mean 1.0 / max 3.0, higher priority expressed as 2-4 repeats).
    Existing source == "counterfactual_mutator" rows in pure_steel_dpo_gates.jsonl survive the rewrite (deduplicated by
    ticket_id or prompt+chosen+rejected hash) unless reset_pool is set or preserve_counterfactuals is False.
    """
    keep_cf = preserve_counterfactuals and not reset_pool
    odir = Path(out_dir) if out_dir is not None else (REPO_ROOT / "data")
    odir.mkdir(parents=True, exist_ok=True)
    sft_path = odir / "pure_steel_sft.jsonl"
    dpo_syn_path = odir / "pure_steel_dpo_syntax.jsonl"
    dpo_gate_path = odir / "pure_steel_dpo_gates.jsonl"
    dpo_cfg_path = odir / "pure_steel_dpo_config.json"

    conn = ensure_rag2_db(db_path)
    try:
        pure_rows = conn.execute(
            """SELECT p.id, p.tool_name, p.error_code, p.title, p.root_cause_rule,
                      p.rejected_args_json, p.chosen_args_json, p.working_json_or_code, p.gate, p.fix_formula,
                      COALESCE(b.ai_family, ''), COALESCE(b.builder_ai_family, ''), COALESCE(b.inspector_ai_family, ''),
                      COALESCE(b.source, ''), COALESCE(b.repo_path, '')
               FROM pure_steel p
               LEFT JOIN bloom_steel b ON b.id = p.bloom_id
               ORDER BY p.frequency_count DESC, p.promoted_at DESC"""
        ).fetchall()
        bloom_dpo_rows = conn.execute(
            """SELECT id, tool_name, error_code, root_cause_rule, rejected_args_json, chosen_args_json,
                      ai_family, builder_ai_family, inspector_ai_family, source
               FROM bloom_steel WHERE ingot_type = 'dpo_single' AND status = 'pending'
               ORDER BY frequency_count DESC, created_at DESC"""
        ).fetchall()
    finally:
        conn.close()

    spec = load_spec()
    spatial_mults = latest_spatial_multipliers(db_path)
    caged_branches: set = load_caged_keys(Path(routing_path) if routing_path else None)
    canary = latest_canary_delta(db_path)
    flagship_vetoed = canary is not None and canary < -MAX_CANARY_DRIFT

    sft_records: List[Dict[str, Any]] = []
    flagship_ids = {r[0] for r in pure_rows if is_flagship_repo(r[14]) and not flagship_vetoed}
    flagship_ids_all = {r[0] for r in pure_rows if is_flagship_repo(r[14])}

    def _tags(rid: str, tool: str) -> Dict[str, float]:
        tags: Dict[str, float] = {}
        if tool in caged_branches:
            tags["q2_local_caged"] = CAGED_WEIGHT
        if rid in flagship_ids:
            tags["flagship"] = FLAGSHIP_WEIGHT
        return tags

    for pid, tool, ecode, title, rule, rej_json, ch_json, working, gate, fix_formula, afam, bfam, ifam, src, _repo in pure_rows:
        layer = infer_layer(ecode, gate)
        weight = compute_curriculum_weight(
            layer, ai_family=afam, builder_ai_family=bfam, inspector_ai_family=ifam,
            error_code=ecode, source=src, tool_branch=tool, caged_branches=caged_branches,
            spatial_multipliers=spatial_mults, flagship=pid in flagship_ids,
        )
        intent = f"{tool}: {fix_formula or rule}"[:480]
        gemma_msgs = build_messages(
            intent, frame_id="0x2001", subnet="10.2.2.0/24",
            op=tool.split(".")[-1][:32] or "studio_build", target="%StudioBuilder", ref="10.2.2.7",
            few_shot=False, fold_system=True, spec=spec,
        )
        qwen_msgs = build_messages(
            intent, frame_id="0x2001", subnet="10.2.2.0/24",
            op=tool.split(".")[-1][:32] or "studio_build", target="%StudioBuilder", ref="10.2.2.7",
            few_shot=False, fold_system=False, spec=spec,
        )
        answer = ch_json if (ch_json and ch_json != "{}") else (working or "{}")
        assistant_text = f"<thought>Guard {ecode or 'RULE'}: {rule}</thought>\n{answer}" if include_thought else answer
        sft_records.append({
            "id": pid,
            "tool_name": tool,
            "error_code": ecode,
            "gate": gate,
            "layer": layer,
            "curriculum_weight": weight,
            "weight_tags": _tags(pid, tool),
            "gemma_messages": gemma_msgs + [{"role": "assistant", "content": assistant_text}],
            "qwen_chatml": _format_qwen_chatml(qwen_msgs + [{"role": "assistant", "content": assistant_text}]),
            "chosen": answer,
            "rejected": rej_json,
        })

    sft_records = apply_l1_cap(sft_records, L1_MAX_SHARE)

    syntax_records: List[Dict[str, Any]] = []
    gate_records: List[Dict[str, Any]] = []
    seen_ids = set()

    def _add_dpo(rid: str, tool: str, ecode: str, rule: str, rej: str, ch: str, afam: str, bfam: str, ifam: str, src: str = "") -> None:
        if rid in seen_ids:
            return
        seen_ids.add(rid)
        layer = infer_layer(ecode)
        weight = compute_curriculum_weight(
            layer, ai_family=afam, builder_ai_family=bfam, inspector_ai_family=ifam,
            error_code=ecode, source=src, tool_branch=tool, caged_branches=caged_branches,
            spatial_multipliers=spatial_mults, flagship=rid in flagship_ids,
        )
        prompt_msgs = build_messages(
            f"Fix {tool} ({ecode or 'GATE'}): {rule}"[:480],
            frame_id="0x2001", subnet="10.2.2.0/24",
            op=tool.split(".")[-1][:32] or "studio_build", target="%StudioBuilder", ref="10.2.2.7",
            few_shot=False, fold_system=True, spec=spec,
        )
        is_syn = layer == "L1_SYNTAX"
        rec = {
            "id": rid,
            "prompt": prompt_msgs[0]["content"],
            "chosen": ch or "{}",
            "rejected": rej or "{}",
            "tool_name": tool,
            "error_code": ecode,
            "layer": layer,
            "curriculum_weight": weight,
            "weight_tags": _tags(rid, tool),
            "dpo_beta": DPO_BETA_SYNTAX if is_syn else DPO_BETA_GATES,
        }
        if is_syn:
            syntax_records.append(rec)
        else:
            gate_records.append(rec)

    for pid, tool, ecode, _, rule, rej, ch, working, _, _, afam, bfam, ifam, src, _repo in pure_rows:
        _add_dpo(pid, tool, ecode, rule, rej, ch if (ch and ch != "{}") else working, afam, bfam, ifam, src)
    for bid, tool, ecode, rule, rej, ch, afam, bfam, ifam, src in bloom_dpo_rows:
        _add_dpo(bid, tool, ecode, rule, rej, ch, afam, bfam, ifam, src)

    def _write_jsonl(p: Path, items: List[Dict[str, Any]]) -> None:
        lines = [json.dumps(x, ensure_ascii=False) for x in items]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")

    # Counterfactual pool for the Round 2 mix: read BEFORE the gates file is rewritten below.
    existing_cf: List[Dict[str, Any]] = []
    seen_cf: set = set()
    if (keep_cf or round2_mix) and dpo_gate_path.is_file():
        for ln in dpo_gate_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(ln) if ln.strip() else None
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("source") == "counterfactual_mutator":
                key = counterfactual_key(rec)
                if key not in seen_cf:
                    seen_cf.add(key)
                    existing_cf.append(rec)
    cf_pool: List[Dict[str, Any]] = []
    for rec in existing_cf if round2_mix else []:
        scode = map_spatial_fault_code(str(rec.get("error_code") or ""))
        # 1.0 + 2.0 * miss_rate (latest adapter_eval_telemetry), replacing the mutator's 0.85x discount
        cf_pool.append(dict(rec, curriculum_weight=round(float(spatial_mults.get(scode, 1.0)), 4)))

    # Export 2x2 SoM Visual Defect Dataset for Gemma 4 (pure_steel_vision_sft.jsonl)
    vision_path = odir / "pure_steel_vision_sft.jsonl"
    vision_records: List[Dict[str, Any]] = []
    if dpo_gate_path.is_file():
        seen_clean = set()
        for ln in dpo_gate_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            c_img = rec.get("clean_som_image")
            m_img = rec.get("mutated_som_image")
            if not (c_img and m_img):
                continue
            tkt = rec.get("shop_ticket") or {}
            locus = tkt.get("locus") or {}
            msgs_rej = build_messages(
                f"Inspect 2x2 SoM view for {rec.get('error_code', 'L3_VISUAL')} defect",
                frame_id="0x2002", subnet="10.2.2.0/24", op="visual_gate_check",
                target="%VisualGate", ref="10.2.2.3", few_shot=False, fold_system=True, spec=spec,
            )
            vision_records.append({
                "id": f"vis-rej-{rec.get('id')}",
                "image": m_img,
                "error_code": rec.get("error_code"),
                "messages": msgs_rej + [{"role": "assistant", "content": json.dumps({
                    "verdict": "REJECT",
                    "code": rec.get("error_code"),
                    "locus": locus,
                }, ensure_ascii=False)}],
            })
            if c_img not in seen_clean:
                seen_clean.add(c_img)
                vision_records.append({
                    "id": f"vis-ok-{rec.get('id')}",
                    "image": c_img,
                    "error_code": None,
                    "messages": msgs_rej + [{"role": "assistant", "content": json.dumps({
                        "verdict": "APPROVE",
                        "code": None,
                        "locus": None,
                    }, ensure_ascii=False)}],
                })

    real_gate_count = len(gate_records)
    mix_real = syntax_records + gate_records  # real pairs only, before preserved counterfactual rows are appended
    if keep_cf:
        gate_records = gate_records + existing_cf
    _write_jsonl(sft_path, sft_records)
    _write_jsonl(dpo_syn_path, syntax_records)
    _write_jsonl(dpo_gate_path, gate_records)
    _write_jsonl(vision_path, vision_records)
    dpo_cfg_path.write_text(
        json.dumps(
            {
                "syntax_dpo": {"file": dpo_syn_path.name, "beta": DPO_BETA_SYNTAX},
                "gates_dpo": {"file": dpo_gate_path.name, "beta": DPO_BETA_GATES},
                "layer_weights": LAYER_WEIGHTS,
                "l1_max_share": L1_MAX_SHARE,
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )

    mix_info: Dict[str, Any] = {}
    if round2_mix:
        mix = build_round2_mix(mix_real, cf_pool, real_share=real_share)
        expanded = normalize_round2_weights(mix)
        mix_path = odir / "pure_steel_round2_mix.jsonl"
        # fixed column set: the trainer loads real and counterfactual rows into one datasets table
        _write_jsonl(mix_path, [{**{k: r.get(k) for k in MIX_COLUMNS}, "weight": r["weight"],
                                 "repeat_index": r["repeat_index"], "repeat_of": r["repeat_of"]} for r in expanded])
        n_real = sum(1 for r in mix if r["mix_source"] == "real_pure_steel")
        mix_info = {
            "round2_mix_path": str(mix_path), "round2_mix_count": len(mix), "round2_real_count": n_real,
            "round2_expanded_count": len(expanded),
            "round2_mean_weight": round(sum(r["weight"] for r in expanded) / len(expanded), 6) if expanded else 0.0,
            "round2_max_weight": max((r["weight"] for r in expanded), default=0.0),
            "round2_counterfactual_count": len(mix) - n_real,
            "round2_real_share": round(n_real / len(mix), 4) if mix else 0.0,
            "counterfactual_pool": len(cf_pool),
        }

    return {
        "ok": True,
        "canary_delta": canary,
        "flagship_boost_vetoed": bool(flagship_vetoed and flagship_ids_all),
        "flagship_records": len(flagship_ids),
        **mix_info,
        "sft_path": str(sft_path),
        "dpo_syntax_path": str(dpo_syn_path),
        "dpo_gates_path": str(dpo_gate_path),
        "vision_sft_path": str(vision_path),
        "dpo_config_path": str(dpo_cfg_path),
        "sft_count": len(sft_records),
        "dpo_syntax_count": len(syntax_records),
        "dpo_gates_count": len(gate_records),
        "dpo_gates_real_count": real_gate_count,
        "counterfactuals_preserved": len(existing_cf) if keep_cf else 0,
        "vision_sft_count": len(vision_records),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export curriculum-weighted SFT and two-tier DPO datasets.")
    parser.add_argument("--db", default="", help="Override system_topology_rag.sqlite path.")
    parser.add_argument("--out-dir", default="", help="Override output directory.")
    parser.add_argument("--include-thought", action="store_true", help="Include <thought> reflections in SFT output.")
    parser.add_argument("--routing", default="", help="Override branch_routing.json (Q2 local_caged keys).")
    parser.add_argument("--round2-mix", action="store_true",
                        help="Also write pure_steel_round2_mix.jsonl: 60%% real PURE_STEEL / 40%% counterfactual_mutator.")
    parser.add_argument("--real-share", type=float, default=ROUND2_REAL_SHARE, help="Real share of the Round 2 mix.")
    parser.add_argument("--preserve-counterfactuals", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep counterfactual_mutator rows already in pure_steel_dpo_gates.jsonl (default on).")
    parser.add_argument("--reset-pool", action="store_true",
                        help="Wipe the counterfactual pool: overrides --preserve-counterfactuals.")
    args = parser.parse_args(argv)

    res = export_all(
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        include_thought=args.include_thought,
        routing_path=Path(args.routing) if args.routing else None,
        round2_mix=args.round2_mix,
        real_share=args.real_share,
        preserve_counterfactuals=args.preserve_counterfactuals,
        reset_pool=args.reset_pool,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
