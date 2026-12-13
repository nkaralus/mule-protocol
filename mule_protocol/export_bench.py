"""Tier 3 Native Dataset Exporter using mule.prompt.build_messages & curriculum weighting.

Exports:
- data/pure_steel_sft.jsonl (Gemma 4 fold_system=True + Qwen 2.5 Coder ChatML, L1_SYNTAX <= 15% cap)
- data/pure_steel_dpo_syntax.jsonl (Layer 1: beta = 0.1)
- data/pure_steel_dpo_gates.jsonl (Layer 2: beta = 0.2)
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
from mule import load_spec  # noqa: E402
from mule.prompt import build_messages  # noqa: E402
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
) -> float:
    w = LAYER_WEIGHTS.get(layer, 2.5)
    if builder_ai_family and inspector_ai_family and builder_ai_family != inspector_ai_family:
        w *= 1.5
    if ai_family == "issue_hunter":
        w *= 1.25
    if source in ("production_addon_harvest", "organic"):
        w *= 1.5
    if caged_branches and tool_branch in caged_branches:
        w *= 1.5
    if spatial_multipliers and error_code:
        scode = map_spatial_fault_code(error_code)
        if scode in UNIFIED_SPATIAL_CODES:
            w *= float(spatial_multipliers.get(scode, 1.0))
    return round(w, 4)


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
) -> Dict[str, Any]:
    """Export curriculum-weighted SFT and two-tier DPO datasets."""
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
                      COALESCE(b.source, '')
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
    caged_branches: set = set()
    routing_p = REPO_ROOT / "data" / "branch_routing.json"
    if routing_p.is_file():
        try:
            caged_branches = set(json.loads(routing_p.read_text(encoding="utf-8")).get("caged_branches") or [])
        except Exception:
            pass

    sft_records: List[Dict[str, Any]] = []
    for pid, tool, ecode, title, rule, rej_json, ch_json, working, gate, fix_formula, afam, bfam, ifam, src in pure_rows:
        layer = infer_layer(ecode, gate)
        weight = compute_curriculum_weight(
            layer, ai_family=afam, builder_ai_family=bfam, inspector_ai_family=ifam,
            error_code=ecode, source=src, tool_branch=tool, caged_branches=caged_branches,
            spatial_multipliers=spatial_mults,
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
            spatial_multipliers=spatial_mults,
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
            "dpo_beta": DPO_BETA_SYNTAX if is_syn else DPO_BETA_GATES,
        }
        if is_syn:
            syntax_records.append(rec)
        else:
            gate_records.append(rec)

    for pid, tool, ecode, _, rule, rej, ch, working, _, _, afam, bfam, ifam, src in pure_rows:
        _add_dpo(pid, tool, ecode, rule, rej, ch if (ch and ch != "{}") else working, afam, bfam, ifam, src)
    for bid, tool, ecode, rule, rej, ch, afam, bfam, ifam, src in bloom_dpo_rows:
        _add_dpo(bid, tool, ecode, rule, rej, ch, afam, bfam, ifam, src)

    def _write_jsonl(p: Path, items: List[Dict[str, Any]]) -> None:
        lines = [json.dumps(x, ensure_ascii=False) for x in items]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")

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

    return {
        "ok": True,
        "sft_path": str(sft_path),
        "dpo_syntax_path": str(dpo_syn_path),
        "dpo_gates_path": str(dpo_gate_path),
        "vision_sft_path": str(vision_path),
        "dpo_config_path": str(dpo_cfg_path),
        "sft_count": len(sft_records),
        "dpo_syntax_count": len(syntax_records),
        "dpo_gates_count": len(gate_records),
        "vision_sft_count": len(vision_records),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export curriculum-weighted SFT and two-tier DPO datasets.")
    parser.add_argument("--db", default="", help="Override system_topology_rag.sqlite path.")
    parser.add_argument("--out-dir", default="", help="Override output directory.")
    parser.add_argument("--include-thought", action="store_true", help="Include <thought> reflections in SFT output.")
    args = parser.parse_args(argv)

    res = export_all(
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        include_thought=args.include_thought,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
