"""Tier 3 Native Dataset Exporter using mule.prompt.build_messages.

Exports:
- data/pure_steel_sft.jsonl (Gemma 4 fold_system=True + Qwen 2.5 Coder no-think ChatML)
- data/pure_steel_dpo_syntax.jsonl (Layer 1: REJECTED_BLOCK / MULE / H_PARAM vs valid slot frames)
- data/pure_steel_dpo_gates.jsonl (Layer 2: REJECTED_GATE / GI_1..3 / OCC_LOCK / VERIFY_FAILED vs COMMITTED)

Run as:
    python -m mule_protocol.export_bench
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

SYNTAX_CODES = {"MULE", "H_PARAM", "JSON_ERROR", "FRAME", "REJECTED_BLOCK", "INVALID_SCHEMA"}


def _is_syntax_layer(error_code: str) -> bool:
    up = (error_code or "").upper()
    return any(c in up for c in SYNTAX_CODES)


def _format_qwen_chatml(messages: List[Dict[str, str]]) -> str:
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    return "\n".join(parts)


def _build_sft_records(
    rows: List[tuple],
    *,
    include_thought: bool = False,
    spec: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    spec = spec or load_spec()
    out: List[Dict[str, Any]] = []
    for pid, tool, ecode, title, rule, rej_json, ch_json, working, gate, fix_formula in rows:
        intent = f"{tool}: {fix_formula or rule}"[:480]
        gemma_msgs = build_messages(
            intent,
            frame_id="0x2001",
            subnet="10.2.2.0/24",
            op=tool.split(".")[-1][:32] or "studio_build",
            target="%StudioBuilder",
            ref="10.2.2.7",
            few_shot=False,
            fold_system=True,
            spec=spec,
        )
        qwen_msgs = build_messages(
            intent,
            frame_id="0x2001",
            subnet="10.2.2.0/24",
            op=tool.split(".")[-1][:32] or "studio_build",
            target="%StudioBuilder",
            ref="10.2.2.7",
            few_shot=False,
            fold_system=False,
            spec=spec,
        )
        answer = ch_json if (ch_json and ch_json != "{}") else (working or "{}")
        if include_thought:
            assistant_text = f"<thought>Guard {ecode or 'RULE'}: {rule}</thought>\n{answer}"
        else:
            assistant_text = answer
        out.append({
            "id": pid,
            "tool_name": tool,
            "error_code": ecode,
            "gate": gate,
            "gemma_messages": gemma_msgs + [{"role": "assistant", "content": assistant_text}],
            "qwen_chatml": _format_qwen_chatml(qwen_msgs + [{"role": "assistant", "content": assistant_text}]),
            "chosen": answer,
            "rejected": rej_json,
        })
    return out


def export_all(
    db_path: Path = RAG2_DB_PATH,
    out_dir: Optional[Path] = None,
    *,
    include_thought: bool = False,
) -> Dict[str, Any]:
    """Export pure_steel_sft.jsonl, pure_steel_dpo_syntax.jsonl, and pure_steel_dpo_gates.jsonl."""
    odir = Path(out_dir) if out_dir is not None else (REPO_ROOT / "data")
    odir.mkdir(parents=True, exist_ok=True)
    sft_path = odir / "pure_steel_sft.jsonl"
    dpo_syn_path = odir / "pure_steel_dpo_syntax.jsonl"
    dpo_gate_path = odir / "pure_steel_dpo_gates.jsonl"

    conn = ensure_rag2_db(db_path)
    try:
        pure_rows = conn.execute(
            """SELECT id, tool_name, error_code, title, root_cause_rule,
                      rejected_args_json, chosen_args_json, working_json_or_code, gate, fix_formula
               FROM pure_steel ORDER BY frequency_count DESC, promoted_at DESC"""
        ).fetchall()
        bloom_dpo_rows = conn.execute(
            """SELECT id, tool_name, error_code, root_cause_rule, rejected_args_json, chosen_args_json
               FROM bloom_steel WHERE ingot_type = 'dpo_single' AND status = 'pending'
               ORDER BY frequency_count DESC, created_at DESC"""
        ).fetchall()
    finally:
        conn.close()

    spec = load_spec()
    sft_records = _build_sft_records(pure_rows, include_thought=include_thought, spec=spec)

    syntax_records: List[Dict[str, Any]] = []
    gate_records: List[Dict[str, Any]] = []
    seen_ids = set()

    def _add_dpo(rid: str, tool: str, ecode: str, rule: str, rej: str, ch: str) -> None:
        if rid in seen_ids:
            return
        seen_ids.add(rid)
        prompt_msgs = build_messages(
            f"Fix {tool} ({ecode or 'GATE'}): {rule}"[:480],
            frame_id="0x2001",
            subnet="10.2.2.0/24",
            op=tool.split(".")[-1][:32] or "studio_build",
            target="%StudioBuilder",
            ref="10.2.2.7",
            few_shot=False,
            fold_system=True,
            spec=spec,
        )
        rec = {
            "id": rid,
            "prompt": prompt_msgs[0]["content"],
            "chosen": ch or "{}",
            "rejected": rej or "{}",
            "tool_name": tool,
            "error_code": ecode,
        }
        if _is_syntax_layer(ecode):
            syntax_records.append(rec)
        else:
            gate_records.append(rec)

    for pid, tool, ecode, _, rule, rej, ch, working, _, _ in pure_rows:
        _add_dpo(pid, tool, ecode, rule, rej, ch if (ch and ch != "{}") else working)
    for bid, tool, ecode, rule, rej, ch in bloom_dpo_rows:
        _add_dpo(bid, tool, ecode, rule, rej, ch)

    def _write_jsonl(p: Path, items: List[Dict[str, Any]]) -> None:
        lines = [json.dumps(x, ensure_ascii=False) for x in items]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")

    _write_jsonl(sft_path, sft_records)
    _write_jsonl(dpo_syn_path, syntax_records)
    _write_jsonl(dpo_gate_path, gate_records)

    return {
        "ok": True,
        "sft_path": str(sft_path),
        "dpo_syntax_path": str(dpo_syn_path),
        "dpo_gates_path": str(dpo_gate_path),
        "sft_count": len(sft_records),
        "dpo_syntax_count": len(syntax_records),
        "dpo_gates_count": len(gate_records),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export Pure Steel SFT and two-layer DPO datasets.")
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
