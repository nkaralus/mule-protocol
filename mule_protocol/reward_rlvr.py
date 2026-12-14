"""Round 4 RLVR scorer: deterministic, shaped, verifiable reward in [0.0, 1.0] for one mule.shop_ticket/v1 remediation.

  +0.25  bare valid JSON       raw output is exactly one JSON object: no <think> tag, no markdown fence, no prose, no duplicate keys
  +0.25  remediation schema    action in {patch_rig, apply_guard} plus the required fields (the object is extracted leniently,
                               so a fenced / thought-wrapped but well-formed record still earns this tier)
  +0.50  verified on the locus  the MuleValidator bus frame is accepted AND
                                 patch_rig + rig model : the patch is applied to a copy of the faulty model; the ticket's fault is
                                                         gone and none of AABB_INTERSECTION / COPLANAR_Z_FIGHT / VIEWPORT_BOUNDS_CLIP /
                                                         DETACHED_HIERARCHY is newly introduced;
                                 patch_rig, no model   : op / target / code equal the ticket's deterministic computed patch;
                                 apply_guard           : code (and tool, when the ticket names one) equal the ticket's.

No GPU, no network, no files. Heavy imports (MuleValidator, forge-2 geometry, mutate_spatial) are lazy and optional.
`verifiable_reward` is shaped for TRL GRPOTrainer reward_funcs (dataset columns `ticket` / `model` arrive as kwargs).
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

W_BARE, W_SCHEMA, W_VERIFIED = 0.25, 0.25, 0.50
REMEDIATION_ACTIONS = ("patch_rig", "apply_guard")
SPATIAL_CODES = ("AABB_INTERSECTION", "COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "DETACHED_HIERARCHY")
CODE_ALIASES = {"Z_FIGHTING": "COPLANAR_Z_FIGHT", "Z_FIGHT": "COPLANAR_Z_FIGHT"}
DETACH_GAP = 1.0  # a child bone whose cubes sit further than this from its parent's cubes is detached

__all__ = [
    "reward", "reward_breakdown", "verifiable_reward", "parse_bare", "parse_lenient", "schema_ok",
    "apply_patch", "spatial_findings", "inspect_aabb_intersection", "inspect_coplanar_z_fight",
    "inspect_viewport_bounds_clip", "inspect_detached_hierarchy", "W_BARE", "W_SCHEMA", "W_VERIFIED",
]


# ---------------------------------------------------------------- parsing
def _no_dupes(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key")
        out[k] = v
    return out


def parse_bare(text: Any) -> Optional[Dict[str, Any]]:
    """The object when `text` is exactly one bare JSON object (whitespace aside), else None."""
    if not isinstance(text, str):
        return None
    body = text.strip()
    if not body.startswith("{") or "```" in body or re.search(r"</?think>", body, re.I):
        return None
    try:
        obj = json.loads(body, object_pairs_hook=_no_dupes)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_lenient(text: Any) -> Optional[Dict[str, Any]]:
    """First JSON object after dropping <think> blocks and markdown fences (None if there is none)."""
    if not isinstance(text, str):
        return None
    body = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.S | re.I)
    body = body.replace("```json", "").replace("```", "")
    dec = json.JSONDecoder(object_pairs_hook=_no_dupes)
    i = body.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(body[i:])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        i = body.find("{", i + 1)
    return None


def _nonempty(obj: Dict[str, Any], key: str) -> bool:
    return isinstance(obj.get(key), str) and bool(obj[key].strip())


def schema_ok(obj: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(obj, dict) or obj.get("action") not in REMEDIATION_ACTIONS or not _nonempty(obj, "code"):
        return False
    if obj["action"] == "patch_rig":
        return _nonempty(obj, "op") and _nonempty(obj, "target")
    return (_nonempty(obj, "tool") or _nonempty(obj, "trap_id")) and _nonempty(obj, "rule")


def _norm_code(code: Any) -> str:
    c = str(code or "").strip().upper()
    return CODE_ALIASES.get(c, c)


# ---------------------------------------------------------------- spatial inspectors (None = clean, dict = finding)
def _bones(model: Dict[str, Any]) -> List[Dict[str, Any]]:
    geos = model.get("minecraft:geometry") if isinstance(model, dict) else None
    return list((geos[0].get("bones") or []) if isinstance(geos, list) and geos and isinstance(geos[0], dict) else [])


def _bone_boxes(bone: Dict[str, Any]) -> List[Tuple[List[float], List[float]]]:
    out = []
    for c in bone.get("cubes") or []:
        o, s = c.get("origin"), c.get("size")
        if isinstance(o, list) and isinstance(s, list) and len(o) == 3 and len(s) == 3:
            out.append(([float(v) for v in o], [float(v) for v in s]))
    return out


def inspect_aabb_intersection(model: Dict[str, Any], eps: float = 0.01) -> Optional[Dict[str, Any]]:
    """Cubes of two different bones whose boxes interpenetrate by more than eps on all three axes."""
    boxes = [(str(b.get("name") or ""), o, s) for b in _bones(model) for o, s in _bone_boxes(b)]
    for i in range(len(boxes)):
        n1, o1, s1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            n2, o2, s2 = boxes[j]
            if n1 != n2 and all(min(o1[k] + s1[k], o2[k] + s2[k]) - max(o1[k], o2[k]) > eps for k in range(3)):
                return {"code": "AABB_INTERSECTION", "bones": [n1, n2]}
    return None


def inspect_coplanar_z_fight(model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Coplanar faces (near / flush / centerline) within 0.001 at 0.5x, 1.0x or 2.0x, plus forge-2's own detector when importable."""
    try:
        from mule_protocol.mutate_spatial import ZFIGHT_SCALES, zfight_patterns
        for sc in ZFIGHT_SCALES:
            hit = zfight_patterns(model, sc)
            if hit:
                return {"code": "COPLANAR_Z_FIGHT", "scale": sc, "patterns": hit}
    except Exception:
        pass
    try:
        from bedrock_forge_2 import geometry
        hit = geometry.inspect_coplanar_z_fight(model)
        if hit:
            return {"code": "COPLANAR_Z_FIGHT", "message": hit.get("message")}
    except Exception:
        pass
    return None


def inspect_viewport_bounds_clip(model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """UV canvas overflow (uv + size past texture_width / texture_height) or forge-2's render-box clip."""
    geos = model.get("minecraft:geometry") if isinstance(model, dict) else None
    if isinstance(geos, list) and geos and isinstance(geos[0], dict):
        desc = geos[0].get("description") or {}
        tw, th = int(desc.get("texture_width") or 64), int(desc.get("texture_height") or 64)
        for b in _bones(model):
            for c in b.get("cubes") or []:
                uv, sz = c.get("uv"), c.get("size")
                if isinstance(uv, list) and len(uv) == 2 and isinstance(sz, list) and len(sz) == 3:
                    if float(uv[0]) + float(sz[0]) > tw or float(uv[1]) + float(sz[2]) > th or float(uv[0]) < 0 or float(uv[1]) < 0:
                        return {"code": "VIEWPORT_BOUNDS_CLIP", "subtype": "A", "bone": b.get("name")}
    try:
        from bedrock_forge_2 import geometry
        hit = geometry.inspect_viewport_bounds_clip(model)
        if hit:
            return {"code": "VIEWPORT_BOUNDS_CLIP", "subtype": hit.get("subtype")}
    except Exception:
        pass
    return None


def inspect_detached_hierarchy(model: Dict[str, Any], max_gap: float = DETACH_GAP) -> Optional[Dict[str, Any]]:
    """A bone whose declared parent does not exist, or whose cubes float more than max_gap from every parent cube."""
    bones = _bones(model)
    by_name = {str(b.get("name")): b for b in bones}
    for b in bones:
        parent = b.get("parent")
        if not parent:
            continue
        if parent not in by_name:
            return {"code": "DETACHED_HIERARCHY", "bone": b.get("name"), "reason": "missing_parent"}
        mine, theirs = _bone_boxes(b), _bone_boxes(by_name[parent])
        if not mine or not theirs:
            continue

        def gap(a: Tuple[List[float], List[float]], c: Tuple[List[float], List[float]]) -> float:
            d = [max(a[0][k] - (c[0][k] + c[1][k]), c[0][k] - (a[0][k] + a[1][k]), 0.0) for k in range(3)]
            return sum(x * x for x in d) ** 0.5

        if min(gap(a, c) for a in mine for c in theirs) > max_gap:
            return {"code": "DETACHED_HIERARCHY", "bone": b.get("name"), "reason": "floating"}
    return None


def spatial_findings(model: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    for fn in (inspect_aabb_intersection, inspect_coplanar_z_fight, inspect_viewport_bounds_clip, inspect_detached_hierarchy):
        hit = fn(model)
        if hit:
            out.add(hit["code"])
    return out


# ---------------------------------------------------------------- applying a patch_rig record to a copy of the model
def _vec3(v: Any) -> Optional[List[float]]:
    if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    return None


def apply_patch(model: Dict[str, Any], rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Deep copy of `model` with the remediation applied, or None when it names a bone/op this scorer cannot apply.

    Supported ops (by substring): reparent -> `parent`; pivot -> `pivot`; uv -> `uv` (else clamped into the canvas);
    anything else with a `delta` ([dx,dy,dz], or a scalar plus `axis`) or `offset_px` is a translation of the bone's cubes.
    """
    m = copy.deepcopy(model)
    bone = next((b for b in _bones(m) if b.get("name") == rec.get("target")), None)
    if bone is None:
        return None
    op = str(rec.get("op") or "").lower()
    cubes = [c for c in bone.get("cubes") or [] if isinstance(c, dict)]
    if "reparent" in op:
        if not isinstance(rec.get("parent"), str):
            return None
        bone["parent"] = rec["parent"]
        return m
    if "pivot" in op:
        piv = _vec3(rec.get("pivot"))
        if piv is None:
            return None
        bone["pivot"] = piv
        return m
    if "uv" in op:
        desc = (m["minecraft:geometry"][0].get("description") or {})
        tw, th = int(desc.get("texture_width") or 64), int(desc.get("texture_height") or 64)
        uv = rec.get("uv")
        for c in cubes:
            sz = c.get("size") or [0, 0, 0]
            if isinstance(uv, list) and len(uv) == 2:
                c["uv"] = [uv[0], uv[1]]
            elif isinstance(c.get("uv"), list) and len(c["uv"]) == 2:
                c["uv"] = [max(0, min(c["uv"][0], tw - sz[0])), max(0, min(c["uv"][1], th - sz[2]))]
        return m
    delta = _vec3(rec.get("delta"))
    if delta is None and isinstance(rec.get("delta"), (int, float)) and not isinstance(rec.get("delta"), bool) and rec.get("axis") in ("x", "y", "z"):
        delta = [0.0, 0.0, 0.0]
        delta["xyz".index(rec["axis"])] = float(rec["delta"])
    if delta is None and isinstance(rec.get("offset_px"), (int, float)) and not isinstance(rec.get("offset_px"), bool):
        delta = [0.0, 0.0, float(rec["offset_px"])]
    if delta is None or not cubes:
        return None
    for c in cubes:
        if _vec3(c.get("origin")):
            c["origin"] = [round(c["origin"][k] + delta[k], 6) for k in range(3)]
    return m


# ---------------------------------------------------------------- verification tier
def _bus_frame_ok(validator: Any = None) -> bool:
    """The deterministic bus precondition used by mutate_spatial's gate: the model_validate frame passes MuleValidator."""
    try:
        if validator is None:
            from mule.validator import MuleValidator
            validator = MuleValidator()
        return bool(validator.validate_raw(json.dumps({
            "frame_id": "0x2001", "time_slot": "SLOT_3_EXECUTE", "subnet": "10.2.2.0/24", "op": "model_validate",
            "target": "%RigRenderer", "ref": "10.2.2.2",
            "exclude": ["untyped_variables", "relative_paths_up_tree", "cross_subnet_queries", "freeform_code_blocks", "synthetic_transactions"],
        }, separators=(",", ":")))[0])
    except Exception:
        return False


def _ticket_code(ticket: Optional[Dict[str, Any]]) -> str:
    fault = (ticket or {}).get("fault") if isinstance((ticket or {}).get("fault"), dict) else {}
    return _norm_code(fault.get("code"))


def _verified(rec: Dict[str, Any], ticket: Optional[Dict[str, Any]], model: Optional[Dict[str, Any]], validator: Any) -> bool:
    if not isinstance(ticket, dict) or not _bus_frame_ok(validator):
        return False
    want = _ticket_code(ticket)
    if not want or _norm_code(rec.get("code")) != want:
        return False
    if rec["action"] == "apply_guard":
        tool = str(ticket.get("tool_name") or (ticket.get("fault") or {}).get("tool") or "")
        return not tool or rec.get("tool") == tool or rec.get("trap_id") == tool
    if isinstance(model, dict) and _bones(model):
        patched = apply_patch(model, rec)
        if patched is None or patched == model:
            return False
        before, after = spatial_findings(model), spatial_findings(patched)
        return want not in after and after <= before
    try:  # no rig to apply it to: must equal the ticket's deterministic computed patch
        from mule_protocol.ticket import synthesize_patch_from_ticket
        ref = synthesize_patch_from_ticket(ticket)
    except Exception:
        ref = None
    if not isinstance(ref, dict):
        return False
    return all(_norm_code(rec.get(k)) == _norm_code(ref.get(k)) if k == "code" else str(rec.get(k)) == str(ref.get(k))
               for k in ("op", "target", "code") if k in ref)


# ---------------------------------------------------------------- public scoring
def reward_breakdown(
    completion: Any,
    ticket: Optional[Dict[str, Any]] = None,
    model: Optional[Dict[str, Any]] = None,
    validator: Any = None,
) -> Dict[str, Any]:
    text = completion if isinstance(completion, str) else ""
    bare = parse_bare(text) is not None
    obj = parse_lenient(text)
    schema = schema_ok(obj)
    verified = bool(schema and _verified(obj, ticket, model, validator))  # type: ignore[arg-type]
    total = (W_BARE if bare else 0.0) + (W_SCHEMA if schema else 0.0) + (W_VERIFIED if verified else 0.0)
    return {"reward": round(min(1.0, max(0.0, total)), 4), "bare_json": bare, "schema": schema, "verified": verified}


def reward(completion: Any, ticket: Optional[Dict[str, Any]] = None, model: Optional[Dict[str, Any]] = None, validator: Any = None) -> float:
    return reward_breakdown(completion, ticket, model, validator)["reward"]


def _text(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[-1], dict):  # TRL conversational format: [{"role": "assistant", "content": ...}]
        return str(c[-1].get("content") or "")
    return ""


def _as_obj(v: Any) -> Optional[Dict[str, Any]]:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            o = json.loads(v)
            return o if isinstance(o, dict) else None
        except ValueError:
            return None
    return None


def verifiable_reward(completions: Iterable[Any], ticket: Optional[Sequence[Any]] = None, model: Optional[Sequence[Any]] = None,
                      **_: Any) -> List[float]:
    """TRL GRPO reward function: one float per completion; `ticket` / `model` are per-row dataset columns (dict or JSON string)."""
    comps = list(completions)
    tickets = list(ticket) if ticket is not None else [None] * len(comps)
    models = list(model) if model is not None else [None] * len(comps)
    return [reward(_text(c), _as_obj(tickets[i]), _as_obj(models[i])) for i, c in enumerate(comps)]
