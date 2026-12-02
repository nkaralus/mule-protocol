"""Voxel glue and LOD dialect: four typed ops on top of the core Mule task block.

  voxel_glue_bond    measure neighbour-affinity bonds (face / edge / corner cohesion) of a volume
  voxel_surface_flow run the tick-budgeted granular / liquid surface flow
  lod_shell_compile  compile tier-complete lod_0..lod_2 structure tiles plus the runJob swap runtime
  lod_tier_swap      plan the tier swap for a viewer distance (hysteresis, tiles, per-tick budget)

Each op is the core spec with `op` pinned to one value and the op's own slots appended (core slots keep their order, then the arguments), so a local
model sees exactly one grammar per op: `gbnf(op)`; `gbnf_union()` lets it pick the op too. Layers, as everywhere in Mule:

  1. constrained decoding  `gbnf(op)` / `json_schema(op)`  (cannot express cross-slot rules)
  2. `validator(op)`        MuleValidator, the syntactic authority
  3. `semantic_check`       the cross-slot rules the grammar and validator cannot state (work caps, tier ids), run as GI_3 by bridge/voxel_gate.py

Slot schemas are identical to the ones bedrock-forge-mcp's router_3b uses for the same ops, so a frame is valid on both sides of the bridge.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from . import load_spec
from .constrain import to_gbnf, to_json_schema
from .validator import MuleValidator

__all__ = ["VOXEL_OPS", "op_spec", "validator", "gbnf", "gbnf_union", "json_schema", "validate_frame", "semantic_check", "SAMPLE"]

_VOLUME = {"type": "string", "enum": ["island", "sky_city", "structure"]}
_INT = lambda lo, hi: {"type": "integer", "minimum": lo, "maximum": hi}  # noqa: E731

VOXEL_OPS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "voxel_glue_bond": {"volume": _VOLUME, "bond": {"type": "string", "enum": ["face", "edge", "corner", "all"]}, "min_cohesion": _INT(0, 100)},
    "voxel_surface_flow": {"volume": _VOLUME, "material": {"type": "string", "enum": ["granular", "liquid"]}, "steps": _INT(1, 256), "budget": _INT(1, 512)},
    "lod_shell_compile": {"volume": _VOLUME, "coarsest": {"type": "string", "enum": ["2x", "4x"]}, "tile": _INT(8, 48)},
    "lod_tier_swap": {"volume": _VOLUME, "distance": _INT(0, 512), "current": _INT(-1, 2)},
}

SAMPLE: Dict[str, Dict[str, Any]] = {
    "voxel_glue_bond": {"volume": "island", "bond": "all", "min_cohesion": 30},
    "voxel_surface_flow": {"volume": "island", "material": "granular", "steps": 32, "budget": 64},
    "lod_shell_compile": {"volume": "island", "coarsest": "4x", "tile": 32},
    "lod_tier_swap": {"volume": "island", "distance": 96, "current": -1},
}

# a cell's best possible cohesion when only that bond kind counts: 6 faces / 14, 12 edges * 0.5 / 14, 8 corners * 0.25 / 14, everything / 14
MAX_COHESION_PCT = {"face": 42, "edge": 42, "corner": 14, "all": 100}
MAX_FLOW_WORK = 16384        # steps * budget: the most cell moves one command may schedule
_CORE_ORDER = ("frame_id", "time_slot", "subnet", "op", "target", "ref", "exclude")


def op_spec(op: str, pins: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The core spec with `op` pinned to one value, the op's slots appended, and optional `pins` ({slot: value}) turned into one-value enums (an echo check)."""
    if op not in VOXEL_OPS:
        raise ValueError(f"unknown voxel op {op!r}; expected one of {sorted(VOXEL_OPS)}")
    spec = copy.deepcopy(load_spec())
    s = spec["slots"]
    s["op"] = {**s["op"], "enum": [op], "maxLength": 32}
    std = list(spec["standard_exclusions"])
    s["exclude"] = {"type": "array", "items": {"type": "string", "enum": std}, "minItems": len(std), "maxItems": len(std), "uniqueItems": True}
    for k, v in (pins or {}).items():
        s[k] = {**s[k], "enum": [v]}
    s.update(copy.deepcopy(VOXEL_OPS[op]))
    spec["title"] = f"MuleVoxel_{op}"
    return spec


_VALIDATORS: Dict[str, MuleValidator] = {}
_GRAMMARS: Dict[str, str] = {}


def validator(op: str) -> MuleValidator:
    if op not in _VALIDATORS:
        _VALIDATORS[op] = MuleValidator(op_spec(op), allowed_ops={op}, require_standard_exclusions=True)
    return _VALIDATORS[op]


def gbnf(op: str) -> str:
    if op not in _GRAMMARS:
        _GRAMMARS[op] = to_gbnf(op_spec(op))
    return _GRAMMARS[op]


def json_schema(op: str) -> Dict[str, Any]:
    return to_json_schema(op_spec(op))


_SKIP = re.compile(r'"(?:[^"\\]|\\.)*"|\[(?:[^\]\\]|\\.)*\]')


def _prefixed(grammar: str, prefix: str) -> str:
    """Rename every rule in a GBNF text (not literals, not character classes) so several grammars can live in one file."""
    names = re.findall(r"^([a-z][a-z0-9-]*) ::=", grammar, re.M)
    word = re.compile(r"(?<![A-Za-z0-9-])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")(?![A-Za-z0-9-])")
    out = []
    for line in grammar.splitlines():
        parts, i = [], 0
        for m in _SKIP.finditer(line):
            parts.append(word.sub(prefix + r"\1", line[i:m.start()]))
            parts.append(m.group(0))
            i = m.end()
        parts.append(word.sub(prefix + r"\1", line[i:]))
        out.append("".join(parts))
    return "\n".join(out)


def gbnf_union() -> str:
    """One grammar for all four ops: `root ::= glue-bond | surface-flow | ...`. The first slots are identical, so the op key picks the branch."""
    roots, body = [], []
    for op in VOXEL_OPS:
        pre = op.replace("_", "-") + "-"
        body.append(_prefixed(gbnf(op), pre).rstrip())
        roots.append(pre + "root")
    return "root ::= " + " | ".join(roots) + "\n" + "\n".join(body) + "\n"


def validate_frame(raw: str) -> Tuple[bool, Dict[str, Any], List[str], Optional[str]]:
    """Validate one raw single-line frame against its own op. Returns (ok, block, errors, op). The validator does the checking; the op is only read to pick it."""
    m = re.search(r'"op":"([a-z_]{1,32})"', raw) if isinstance(raw, str) else None
    op = m.group(1) if m else None
    if op not in VOXEL_OPS:
        return False, {}, [f"op must be one of {sorted(VOXEL_OPS)}"], None
    ok, block, errs = validator(op).validate_raw(raw)
    if ok:
        errs = semantic_check(block)
        ok, block = (not errs), (block if not errs else {})
    return ok, block, errs, op


def semantic_check(block: Dict[str, Any]) -> List[str]:
    """Cross-slot rules the grammar cannot state (GI_3 for voxel ops). Empty list = fine."""
    op, errs = block.get("op"), []
    if op == "voxel_surface_flow" and block["steps"] * block["budget"] > MAX_FLOW_WORK:
        errs.append(f"steps * budget = {block['steps'] * block['budget']} exceeds {MAX_FLOW_WORK}: split the flow into several commands")
    if op == "voxel_glue_bond" and block["min_cohesion"] > MAX_COHESION_PCT[block["bond"]]:
        errs.append(f"min_cohesion {block['min_cohesion']} is above the most a {block['bond']}-bonded cell can have ({MAX_COHESION_PCT[block['bond']]}): no cell could pass")
    return errs
