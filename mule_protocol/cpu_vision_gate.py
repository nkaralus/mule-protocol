"""CPU-first gate for render_rig_views (adapter only; NOT wired into the live Gauntlet or routing).

bedrock-forge-2 `render.classify_model_defects(doc, kind=, joint_tolerance=)` (9e31a19) returns a pure-CPU dict:
`{"defect_code": str, "codes": [str, ...], "needs_vision_review": bool, "reasons": [str, ...]}`.
`gate_verdict` maps that dict onto the vision inspector's answer shape (`verdict` / `code` / `locus`):

* needs_vision_review False -> the deterministic verdict, `route="deterministic_cpu"`, no GPU / VLM call.
* needs_vision_review True  -> an escalation record, `route="vision_model"`, carrying the deterministic context.

The classifier is passed in as data, so this module never imports bedrock-forge-2.
"""
from __future__ import annotations

from typing import Any, Dict, List

CANONICAL_CODES = ("CLEAN", "AABB_INTERSECTION", "COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "DETACHED_HIERARCHY")
ROUTE_CPU = "deterministic_cpu"
ROUTE_VISION = "vision_model"
LOCUS_UNSPECIFIED = "unspecified"  # the classifier names no bone; the vision answer's locus stays explicit about that


def _codes_of(result: Dict[str, Any]) -> List[str]:
    codes = result.get("codes")
    if codes is None:
        codes = [result.get("defect_code")] if result.get("defect_code") else None
    if not isinstance(codes, list) or not codes or not all(isinstance(c, str) for c in codes):
        raise ValueError("classify_model_defects result needs `defect_code` / `codes`")
    return list(codes)


def gate_verdict(result: Dict[str, Any]) -> Dict[str, Any]:
    """Map one `classify_model_defects` result onto the canonical vision-gate verdict (or an escalation record)."""
    if not isinstance(result, dict) or "needs_vision_review" not in result:
        raise ValueError("classify_model_defects result needs `needs_vision_review`")
    codes = _codes_of(result)
    code = str(result.get("defect_code") or codes[0])
    reasons = result.get("reasons", result.get("defects")) or []
    context = {"defect_code": code, "codes": codes, "reasons": [str(r) for r in reasons]}
    if result["needs_vision_review"]:
        return {"route": ROUTE_VISION, "source": "escalated_to_vision", "needs_vision_review": True, "gpu_call": True,
                "verdict": None, "code": None, "deterministic": context}
    if code not in CANONICAL_CODES:  # never invent a label the vision schema does not have: let the VLM decide
        return {"route": ROUTE_VISION, "source": "escalated_to_vision", "needs_vision_review": True, "gpu_call": True,
                "verdict": None, "code": None, "deterministic": context, "escalation_reason": f"code outside the canonical enum: {code}"}
    clean = code == "CLEAN"
    return {"route": ROUTE_CPU, "source": "deterministic_cpu", "needs_vision_review": False, "gpu_call": False,
            "verdict": "APPROVE" if clean else "REJECT", "code": code,
            "locus": {"entity_or_bone": "none" if clean else LOCUS_UNSPECIFIED},
            "codes": codes, "reasons": context["reasons"]}
