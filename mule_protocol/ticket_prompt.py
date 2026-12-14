"""Canonical Stage A prompt: one mule.shop_ticket/v1 JSON in, one remediation record out.

Single source of truth for export_bench (SFT / DPO / Round 2 mix), eval_adapter (eval_holdout.jsonl) and any live
Rung 1 caller (shop_floor.py can `from mule_protocol.ticket_prompt import remediation_messages`), so train, eval and
inference all see byte-identical prompts.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

REMEDIATION_SYSTEM = (
    "You are a repair component, not an assistant.\n"
    "The user message is one mule.shop_ticket/v1 JSON object describing a fault.\n"
    "Reply with exactly one JSON object on one line: the remediation record for fault.code at locus.target_file "
    "(patch_rig: action, op, target, code, ... | apply_guard: action, trap_id, tool, code, rule).\n"
    "No markdown. No code fences. No thinking tags. Never ask questions."
)


def _strict_obj(text: str) -> Dict[str, Any]:
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


def ticket_for_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """The mule.shop_ticket/v1 of a PURE_STEEL trajectory: its recorded ticket (`rejected`), else one rebuilt from the row."""
    from mule_protocol.ticket import SCHEMA_VERSION, build_shop_ticket

    rej = _strict_obj(str(row.get("rejected") or ""))
    if isinstance(rej.get("fault"), dict):
        return {"schema": SCHEMA_VERSION, **{k: v for k, v in rej.items() if k != "schema"}}
    shop = row.get("shop_ticket")
    if isinstance(shop, dict) and isinstance(shop.get("fault"), dict):
        return {"schema": SCHEMA_VERSION, **{k: v for k, v in shop.items() if k != "schema"}}
    chosen = _strict_obj(str(row.get("chosen") or ""))
    tkt = build_shop_ticket(
        layer=str(row.get("layer") or "L2_GATE"), gate=str(row.get("gate") or row.get("tool_name") or ""),
        code=str(row.get("error_code") or ""), message=str(row.get("tool_name") or ""),
        target_file=str(chosen.get("target") or chosen.get("tool") or ""), top_rag_recipes=[],
    )
    return tkt.to_dict()


def ticket_user_text(ticket: Dict[str, Any]) -> str:
    return json.dumps(ticket, ensure_ascii=False, separators=(",", ":"))


def remediation_messages(ticket: Dict[str, Any], *, fold_system: bool = False) -> List[Dict[str, str]]:
    """Chat messages for one ticket. fold_system=True (Gemma): the system text is folded into the single user turn."""
    user = ticket_user_text(ticket)
    if fold_system:
        return [{"role": "user", "content": f"{REMEDIATION_SYSTEM}\n\n{user}"}]
    return [{"role": "system", "content": REMEDIATION_SYSTEM}, {"role": "user", "content": user}]


def chatml(messages: List[Dict[str, str]]) -> str:
    return "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages)


def chatml_with_answer(ticket: Dict[str, Any], answer: str) -> str:
    return chatml(remediation_messages(ticket) + [{"role": "assistant", "content": answer}])
