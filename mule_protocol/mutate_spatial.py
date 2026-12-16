"""Bedrock-Only Counterfactual Spatial Fault Injector (python -m mule_protocol.mutate_spatial --engine bedrock).

Generates 4x-5x deterministic counterfactual mutations across the 4 unified spatial fault codes:
- AABB_INTERSECTION: shift adjacent non-parent/child cubes inward by 0.05..0.50 units
- COPLANAR_Z_FIGHT: align two distinct faces on separate cubes onto the same plane (< 0.001 units)
- VIEWPORT_BOUNDS_CLIP: shift cube uv origin so uv + size exceeds texture bounds
- DETACHED_HIERARCHY: translate a child cube +2.5 units off its parent bone's support volume

Mandatory Deterministic Gate Proof:
Runs every mutated .geo.json through MuleValidator -> GI_1..GI_3 -> model_validate (geometry.validate) /
coplanar surface-law check, keeping the (ShopTicket_prompt, chosen=original_golden, rejected=mutated) pair
ONLY if it fails with the exact expected ShopTicket fault code, tagging source="counterfactual_mutator" (0.85x weight
scaled by 1.0 + 2.0 * miss_rate) in data/pure_steel_dpo_gates.jsonl.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BF2_ROOT = REPO_ROOT.parent / "bedrock-forge-2"
if (BF2_ROOT / "src").is_dir() and str(BF2_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(BF2_ROOT / "src"))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402
from mule.prompt import build_messages  # noqa: E402
from mule.validator import MuleValidator  # noqa: E402
from mule_protocol.eval_adapter import latest_spatial_multipliers  # noqa: E402
from mule_protocol.export_bench import DPO_BETA_GATES  # noqa: E402
from mule_protocol import som_pins  # noqa: E402
from mule_protocol.som_pins import neutral_spec_for_model  # noqa: E402
from mule_protocol.ticket import build_shop_ticket  # noqa: E402
from mule_protocol.ticket_prompt import remediation_messages, ticket_for_row  # noqa: E402

INWARD_SHIFTS = (0.05, 0.15, 0.25, 0.35, 0.50)
Z_FIGHT_SHIMMER_DELTA = 0.0002   # sub-threshold shimmer: < 0.001 at 0.5x, 1.0x and 2.0x
ZFIGHT_SCALES = (0.5, 1.0, 2.0)
ZFIGHT_EPS = 0.001
DETACH_OFFSETS = (2.5, 3.0, 4.0, 5.0)
UV_OVERFLOWS = (16, 32, 48, 64)
# Round 2 oversampling of the two fault codes Round 1 missed (COPLANAR_Z_FIGHT 0%, VIEWPORT_BOUNDS_CLIP 57%): per model, the
# gate-verified variant count of the primary bone pair / bone is multiplied by this factor using extra bone pairs / bones.
OVERSAMPLE_FACTORS = {"COPLANAR_Z_FIGHT": 4.0, "VIEWPORT_BOUNDS_CLIP": 2.5}
MAX_EXTRA_PAIRS = 24


def _cubes_overlap(o1: List[float], s1: List[float], o2: List[float], s2: List[float], eps: float = 1e-4) -> bool:
    return all(min(o1[k] + s1[k], o2[k] + s2[k]) - max(o1[k], o2[k]) > eps for k in range(3))


def _geo_cubes(model: Dict[str, Any]) -> List[Tuple[List[float], List[float]]]:
    geos = model.get("minecraft:geometry") or []
    bones = geos[0].get("bones", []) if geos and isinstance(geos[0], dict) else []
    cubes: List[Tuple[List[float], List[float]]] = []
    for b in bones:
        for c in b.get("cubes") or []:
            o, s = c.get("origin"), c.get("size")
            if isinstance(o, list) and isinstance(s, list) and len(o) == 3 and len(s) == 3:
                cubes.append(([float(v) for v in o], [float(v) for v in s]))
    return cubes


def zfight_patterns(model: Dict[str, Any], scale: float = 1.0) -> List[str]:
    """Coplanar z-fight patterns present in the model at `scale` (cube coordinates multiplied by it).

    near      two faces on separate cubes 0 < distance < 0.001 apart (footprints overlapping on the other two axes)
    flush     two SAME-SIDE faces (both min or both max) at distance exactly 0 over an overlapping footprint
              (opposite-side contact, i.e. abutting cubes, is NOT a z-fight and is never flagged)
    centerline  two cubes whose inner faces both sit on the x = 0.0 plane (|x| < 0.001) over an overlapping y/z footprint
    """
    cubes = [([v * scale for v in o], [v * scale for v in sz]) for o, sz in _geo_cubes(model)]
    found: List[str] = []
    for i in range(len(cubes)):
        o1, s1 = cubes[i]
        m1 = [o1[k] + s1[k] for k in range(3)]
        for j in range(i + 1, len(cubes)):
            o2, s2 = cubes[j]
            m2 = [o2[k] + s2[k] for k in range(3)]
            for ax in range(3):
                other = [k for k in range(3) if k != ax]
                if not all(min(m1[k], m2[k]) - max(o1[k], o2[k]) > ZFIGHT_EPS for k in other):
                    continue
                for side1, f1 in ((0, o1[ax]), (1, m1[ax])):
                    for side2, f2 in ((0, o2[ax]), (1, m2[ax])):
                        d = abs(f1 - f2)
                        if 0.0 < d < ZFIGHT_EPS and "near" not in found:
                            found.append("near")
                        elif d == 0.0 and side1 == side2 and "flush" not in found:
                            found.append("flush")
                if ax == 0:
                    left, right = (m1[0], o2[0]) if m1[0] <= o2[0] + ZFIGHT_EPS else (m2[0], o1[0])
                    if abs(left) < ZFIGHT_EPS and abs(right) < ZFIGHT_EPS and "centerline" not in found:
                        # both inner faces on the x = 0 plane (cube 1 left of 2, or 2 left of 1)
                        if (m1[0] <= ZFIGHT_EPS and o2[0] >= -ZFIGHT_EPS) or (m2[0] <= ZFIGHT_EPS and o1[0] >= -ZFIGHT_EPS):
                            found.append("centerline")
    return found


def _check_coplanar_z_fight(model: Dict[str, Any], scale: float = 1.0) -> bool:
    return bool(zfight_patterns(model, scale))


def _zfight_at_all_scales(model: Dict[str, Any]) -> bool:
    return all(_check_coplanar_z_fight(model, sc) for sc in ZFIGHT_SCALES)


def _check_aabb_intersection(model: Dict[str, Any]) -> bool:
    geos = model.get("minecraft:geometry") or []
    bones = geos[0].get("bones", []) if geos and isinstance(geos[0], dict) else []
    cubes: List[Tuple[str, List[float], List[float]]] = []
    for b in bones:
        bname = str(b.get("name") or "")
        for c in b.get("cubes") or []:
            o, s = c.get("origin"), c.get("size")
            if isinstance(o, list) and isinstance(s, list) and len(o) == 3 and len(s) == 3:
                cubes.append((bname, [float(v) for v in o], [float(v) for v in s]))
    for i in range(len(cubes)):
        b1, o1, s1 = cubes[i]
        for j in range(i + 1, len(cubes)):
            b2, o2, s2 = cubes[j]
            if b1 != b2 and _cubes_overlap(o1, s1, o2, s2, eps=0.01):
                return True
    return False


def _verify_mutation_gate(model: Dict[str, Any], expected_code: str) -> Tuple[bool, str]:
    """Run MuleValidator + Bedrock geometry.validate + surface-law check; return (matched, detail)."""
    mv = MuleValidator()
    ok_m, _, errs_m = mv.validate_raw(json.dumps({
        "frame_id": "0x2001",
        "time_slot": "SLOT_3_EXECUTE",
        "subnet": "10.2.2.0/24",
        "op": "model_validate",
        "target": "%RigRenderer",
        "ref": "10.2.2.2",
        "exclude": ["untyped_variables", "relative_paths_up_tree", "cross_subnet_queries", "freeform_code_blocks", "synthetic_transactions"],
    }, separators=(",", ":")))
    if not ok_m:
        return False, "; ".join(errs_m)

    from bedrock_forge_2 import geometry
    rep = geometry.validate(model, "entity")
    err_blob = " ".join(rep.errors).lower()

    if expected_code == "AABB_INTERSECTION":
        if _check_aabb_intersection(model):
            return True, "non-parent/child AABB overlap detected"
        return False, "no AABB overlap detected"
    if expected_code == "COPLANAR_Z_FIGHT":
        if _zfight_at_all_scales(model):
            from bedrock_forge_2 import geometry as _geo
            hit = _geo.inspect_coplanar_z_fight(model, scales=ZFIGHT_SCALES)  # forge-2's own detector (delta > 0 only)
            kinds = "/".join(zfight_patterns(model))
            if hit:
                return True, f"{hit['message']} [{kinds}]"
            return True, f"coplanar faces ({kinds}) < 0.001 units detected at 0.5x / 1.0x / 2.0x"
        return False, "no coplanar z-fighting detected at every scale"
    if expected_code == "VIEWPORT_BOUNDS_CLIP":
        if not rep.ok and ("uv" in err_blob or "bound" in err_blob or "exceeds" in err_blob):
            return True, rep.errors[0]
        hit = geometry.inspect_viewport_bounds_clip(model)  # Subtype B has no geometry.validate error
        if hit:
            return True, f"{hit['subtype']}: {hit['message']}"
        return False, "no UV/bounds clip detected"
    if expected_code == "DETACHED_HIERARCHY":
        if not rep.ok and ("floating" in err_blob or "disconnected" in err_blob or "gap" in err_blob):
            return True, rep.errors[0]
        return False, "no detached/floating part detected"
    if expected_code == "PBR_MISSING_COLOR":
        if isinstance(model.get("minecraft:texture_set"), dict) and not model["minecraft:texture_set"].get("color"):
            return True, "texture_set missing companion color PNG"
        return False, "color present"
    if expected_code == "MERS_CHANNEL_OUT_OF_RANGE":
        if isinstance(model.get("_mers_meta"), dict) and model["_mers_meta"].get("out_of_range"):
            return True, "MERS channel value or dimensions out of range"
        return False, "MERS valid"
    if expected_code == "UV_BLEED_OVERLAP":
        if not rep.ok and "uv" in err_blob:
            return True, rep.errors[0]
        geos = model.get("minecraft:geometry") or []
        bones = geos[0].get("bones", []) if geos else []
        uvs = [tuple(c["uv"]) for b in bones for c in (b.get("cubes") or []) if isinstance(c.get("uv"), list)]
        if len(uvs) != len(set(uvs)):
            return True, "duplicate/overlapping UV island coordinates"
        return False, "no UV overlap"
    if expected_code == "MIRROR_INFLATE_TRAP":
        geos = model.get("minecraft:geometry") or []
        bones = geos[0].get("bones", []) if geos else []
        for b in bones:
            for c in b.get("cubes") or []:
                if isinstance(c.get("inflate"), (int, float)) and c["inflate"] < 0:
                    return True, f"negative inflate {c['inflate']} on {b.get('name')}"
                if c.get("mirror") is True:
                    return True, f"mirror=true UV distortion on {b.get('name')}"
        return False, "no mirror/inflate trap"
    if expected_code == "HIERARCHY_CYCLE_OR_ORPHAN":
        geos = model.get("minecraft:geometry") or []
        bones = geos[0].get("bones", []) if geos else []
        names = {str(b.get("name") or "") for b in bones}
        for b in bones:
            par = b.get("parent")
            if par and (par not in names or par == b.get("name")):
                return True, f"cyclic or orphan parent {par!r} on {b.get('name')}"
        return False, "no hierarchy cycle/orphan"
    if expected_code == "PIVOT_SOCKET_DETACH":
        geos = model.get("minecraft:geometry") or []
        bones = geos[0].get("bones", []) if geos else []
        by_name = {str(b.get("name") or ""): b for b in bones}
        for b in bones:
            par = by_name.get(str(b.get("parent") or ""))
            piv = b.get("pivot")
            if par and isinstance(piv, list) and len(piv) == 3 and (par.get("cubes") or []):
                pc = par["cubes"][0]
                po, ps = pc.get("origin", [0, 0, 0]), pc.get("size", [0, 0, 0])
                dist = max(0.0, *(max(float(po[k]) - float(piv[k]), float(piv[k]) - (float(po[k]) + float(ps[k]))) for k in range(3)))
                if dist > 4.0:
                    return True, f"pivot {piv} detached by {dist:.2f} px from parent {par.get('name')}"
        return False, "no detached pivot"
    if expected_code == "COMPOUND_KINEMATIC_CLIP":
        anims = model.get("animations") or {}
        for aname, adoc in anims.items():
            for bname, bdata in (adoc.get("bones") or {}).items():
                for ts, rot in (bdata.get("rotation") or {}).items():
                    if isinstance(rot, list) and any(abs(float(v)) >= 90.0 for v in rot):
                        return True, f"keyframe rotation {rot} on {bname} clips at {ts}s"
        return False, "no compound kinematic clip"
    if expected_code == "MOLANG_QUERY_OR_LINK_BROKEN":
        anims = model.get("animations") or {}
        for aname, adoc in anims.items():
            for bname, bdata in (adoc.get("bones") or {}).items():
                for ts, rot in (bdata.get("rotation") or {}).items():
                    if isinstance(rot, list) and any(isinstance(v, str) and v.count("(") != v.count(")") for v in rot):
                        return True, f"malformed Molang expression in {aname}/{bname}"
        return False, "no broken Molang"
    if expected_code == "DANGLING_RESOURCE_REF":
        ce = (model.get("minecraft:client_entity") or {}).get("description") or {}
        geos = ce.get("geometry") or {}
        texs = ce.get("textures") or {}
        known_geos = set(model.get("_available_geometries") or [])
        known_texs = set(model.get("_available_textures") or [])
        for k, v in geos.items():
            if known_geos and v not in known_geos:
                return True, f"dangling geometry ref {k} -> {v}"
            if isinstance(v, str) and "missing" in v:
                return True, f"dangling geometry ref {k} -> {v}"
        for k, v in texs.items():
            if known_texs and v not in known_texs:
                return True, f"dangling texture ref {k} -> {v}"
            if isinstance(v, str) and "missing" in v:
                return True, f"dangling texture ref {k} -> {v}"
        return False, "no dangling resource ref"
    if expected_code == "BROKEN_ENTITY_BRIDGE":
        bp_id = ((model.get("minecraft:entity") or {}).get("description") or {}).get("identifier")
        rp_id = ((model.get("minecraft:client_entity") or {}).get("description") or {}).get("identifier")
        if bp_id and rp_id and bp_id != rp_id:
            return True, f"BP/RP identifier mismatch: {bp_id} != {rp_id}"
        return False, "no broken entity bridge"
    if expected_code == "RENDER_CONTROLLER_MISMATCH":
        ce_desc = (model.get("minecraft:client_entity") or {}).get("description") or {}
        declared_geos = set((ce_desc.get("geometry") or {}).keys())
        declared_texs = set((ce_desc.get("textures") or {}).keys())
        rcs = model.get("render_controllers") or {}
        for rc_name, rc_body in rcs.items():
            for g_expr in (rc_body.get("geometry") or []):
                if isinstance(g_expr, str) and g_expr.startswith("Geometry.") and g_expr.split(".", 1)[1] not in declared_geos:
                    return True, f"render controller {rc_name} references undeclared {g_expr}"
            for t_expr in (rc_body.get("textures") or []):
                if isinstance(t_expr, str) and t_expr.startswith("Texture.") and t_expr.split(".", 1)[1] not in declared_texs:
                    return True, f"render controller {rc_name} references undeclared {t_expr}"
        return False, "no render controller mismatch"
    if expected_code == "SCRIPT_OR_ITEM_REF_ORPHAN":
        item_desc = ((model.get("minecraft:item") or {}).get("components") or {}).get("minecraft:icon")
        icon_name = item_desc.get("textures", {}).get("default") if isinstance(item_desc, dict) else item_desc
        tex_atlas = set((model.get("_item_texture_atlas") or {}).keys())
        if isinstance(icon_name, str) and icon_name not in tex_atlas:
            return True, f"orphan item icon {icon_name} missing from item_texture.json"
        return False, "no orphan item/script ref"
    return False, "unknown expected_code"


def changed_bone(model: Dict[str, Any], mutated: Dict[str, Any]) -> Optional[str]:
    """Name of the first bone whose definition differs between the golden and the mutated model (None if none/no geo)."""
    def _bones(m: Dict[str, Any]) -> List[Dict[str, Any]]:
        geos = m.get("minecraft:geometry") or []
        return list((geos[0].get("bones") or []) if geos and isinstance(geos[0], dict) else [])

    before, after = _bones(model), _bones(mutated)
    for i, b in enumerate(after):
        if i >= len(before) or b != before[i]:
            return str(b.get("name") or f"bone_{i + 1}")
    return None


def inject_viewport_bounds_clip(
    model: Dict[str, Any], *, bone_index: int = 0, cube_index: int = 0,
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """VIEWPORT_BOUNDS_CLIP counterfactuals, both subtypes: [(subtype, tag, mutated_model), ...].

    Subtype A, UV canvas overflow: the cube uv origin moves outward until uv[0] + size[0] > texture_width and/or
    uv[1] + size[2] > texture_height (plus the legacy both-axes overflow).
    Subtype B, render-box / scale clip: the cube origin is translated outward past visible_bounds_width/height, by 1.0x
    and by 2.0x the overshoot. Needs visible_bounds_* in the description (skipped otherwise).
    The caller still proves every mutation with MuleValidator + geometry.validate / inspect_viewport_bounds_clip.
    """
    geos = model.get("minecraft:geometry") or []
    if not geos or not isinstance(geos[0], dict):
        return []
    desc = geos[0].get("description") or {}
    tex_w = int(desc.get("texture_width") or 64)
    tex_h = int(desc.get("texture_height") or 64)
    try:
        cube = geos[0]["bones"][bone_index]["cubes"][cube_index]
        size = [float(v) for v in cube["size"]]
    except (KeyError, IndexError, TypeError, ValueError):
        return []
    out: List[Tuple[str, str, Dict[str, Any]]] = []

    def _mut() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        m = copy.deepcopy(model)
        return m, m["minecraft:geometry"][0]["bones"][bone_index]["cubes"][cube_index]

    for ov in UV_OVERFLOWS:  # A1: both axes (legacy tags kept)
        m, c = _mut()
        c["uv"] = [tex_w + ov, tex_h + ov]
        out.append(("A", f"uv_overflow_{ov}", m))
    for ov in (1, 4, 8):
        m, c = _mut()  # A2: u axis only, uv[0] + size[0] > texture_width
        c["uv"] = [int(tex_w - size[0]) + ov, int(c.get("uv", [0, 0])[1]) if isinstance(c.get("uv"), list) else 0]
        out.append(("A", f"uv_u_overflow_{ov}", m))
        m, c = _mut()  # A3: v axis only, uv[1] + size[2] > texture_height
        c["uv"] = [int(c.get("uv", [0, 0])[0]) if isinstance(c.get("uv"), list) else 0, int(tex_h - size[2]) + ov]
        out.append(("A", f"uv_v_overflow_{ov}", m))

    vb_w, vb_h = desc.get("visible_bounds_width"), desc.get("visible_bounds_height")
    vb_off = desc.get("visible_bounds_offset")
    if isinstance(vb_w, (int, float)) and isinstance(vb_h, (int, float)) and vb_w > 0 and vb_h > 0:
        ox, oy, oz = (float(v) for v in vb_off) if isinstance(vb_off, list) and len(vb_off) == 3 else (0.0, 0.0, 0.0)
        max_x, max_y, max_z = ox * 16 + vb_w * 8.0, oy * 16 + vb_h * 8.0, oz * 16 + vb_w * 8.0
        for scale in (1.0, 2.0):
            push = 1.0 * scale  # overshoot beyond the box edge: 1 px at 1.0x, 2 px at 2.0x
            for axis_name, axis, edge in (("x", 0, max_x), ("y", 1, max_y), ("z", 2, max_z)):
                m, c = _mut()
                origin = [float(v) for v in c["origin"]]
                origin[axis] = edge + push  # the whole cube now sits outside the render box on this axis
                c["origin"] = origin
                out.append(("B", f"render_box_{axis_name}_{scale:.1f}x", m))
    return out


def inject_coplanar_z_fight(
    model: Dict[str, Any], *, bone_a: int, bone_b: int,
) -> List[Tuple[str, str, Dict[str, Any]]]:
    """COPLANAR_Z_FIGHT counterfactuals, three deterministic patterns: [(pattern, tag, mutated_model), ...].

    Only cube B (first cube of `bone_b`) moves, except the centerline pattern, which moves A and B onto x = 0.
      flush       delta = 0.0     B's far face lands exactly on A's far face (same side, footprints overlap), per axis
      shimmer     delta = 0.0002  the same, B's face 0.0002 past A's: below the 0.001 threshold at 0.5x / 1.0x / 2.0x
      centerline  left/right panels (A and B) whose inner faces both collapse onto the x = 0.0 plane
    Patterns that the clean model already shows are skipped, so a hit always comes from the mutation.
    The caller still proves every mutation through MuleValidator + the scale-sweep gate.
    """
    geos = model.get("minecraft:geometry") or []
    if not geos or not isinstance(geos[0], dict):
        return []
    try:
        ca = geos[0]["bones"][bone_a]["cubes"][0]
        cb = geos[0]["bones"][bone_b]["cubes"][0]
        oa, sa = [float(v) for v in ca["origin"]], [float(v) for v in ca["size"]]
        sb = [float(v) for v in cb["size"]]
    except (KeyError, IndexError, TypeError, ValueError):
        return []
    clean = set(zfight_patterns(model))
    out: List[Tuple[str, str, Dict[str, Any]]] = []

    def _b_to(origin: List[float]) -> Dict[str, Any]:
        m = copy.deepcopy(model)
        m["minecraft:geometry"][0]["bones"][bone_b]["cubes"][0]["origin"] = [round(v, 6) for v in origin]
        return m

    def _far_aligned(axis: int, extra: float) -> List[float]:
        origin = [oa[k] + (sa[k] - sb[k]) / 2.0 + 0.25 * min(sa[k], sb[k]) for k in range(3)]  # off-centre: no accidental coincident faces on the two other axes
        origin[axis] = oa[axis] + sa[axis] - sb[axis] + extra     # B's far face = A's far face (+ extra)
        return origin

    for axis, name in enumerate("xyz"):
        if "flush" not in clean:
            out.append(("flush", f"coplanar_flush_{name}_0.0", _b_to(_far_aligned(axis, 0.0))))
        if "near" not in clean:
            out.append(("shimmer", f"coplanar_shimmer_{name}_{Z_FIGHT_SHIMMER_DELTA}", _b_to(_far_aligned(axis, Z_FIGHT_SHIMMER_DELTA))))

    if "centerline" not in clean:
        m = copy.deepcopy(model)
        bones = m["minecraft:geometry"][0]["bones"]
        a_o = [float(v) for v in bones[bone_a]["cubes"][0]["origin"]]
        b_o = [float(v) for v in bones[bone_b]["cubes"][0]["origin"]]
        a_o[0] = -sa[0]                      # left panel: inner (max-x) face on x = 0.0
        b_o[0] = 0.0                         # right panel: inner (min-x) face on x = 0.0
        b_o[1], b_o[2] = a_o[1], a_o[2]      # share the y/z footprint so the collapsed faces overlap
        bones[bone_a]["cubes"][0]["origin"] = [round(v, 6) for v in a_o]
        bones[bone_b]["cubes"][0]["origin"] = [round(v, 6) for v in b_o]
        out.append(("centerline", "coplanar_centerline_x0", m))
    return out


def generate_mutations_for_geo(
    model: Dict[str, Any],
    *,
    target_file: str = "model.geo.json",
    spatial_multipliers: Optional[Dict[str, float]] = None,
    render_som: bool = False,
    som_dir: Optional[Path] = None,
    crop_to_locus: bool = False,
    oversample: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Generate and gate-proof 4x-5x counterfactual DPO pairs for a single golden .geo.json.

    `oversample` (default OVERSAMPLE_FACTORS; {} disables) multiplies the gate-verified variant count of COPLANAR_Z_FIGHT
    (4.0x) and VIEWPORT_BOUNDS_CLIP (2.5x): the primary bone pair / bone is always kept, extra pairs / bones (tag suffix
    "@<bone idx>") fill the remainder, every one of them still proven by _verify_mutation_gate (MuleValidator +
    geometry.validate / the coplanar scale sweep / inspect_viewport_bounds_clip)."""
    factors = OVERSAMPLE_FACTORS if oversample is None else oversample
    geos = model.get("minecraft:geometry") or []
    if not geos or not isinstance(geos[0], dict):
        return []
    bones = geos[0].get("bones") or []
    desc = geos[0].get("description") or {}
    tex_w = int(desc.get("texture_width") or 64)
    tex_h = int(desc.get("texture_height") or 64)
    mults = spatial_multipliers or {
        "AABB_INTERSECTION": 1.0,
        "COPLANAR_Z_FIGHT": 1.0,
        "VIEWPORT_BOUNDS_CLIP": 1.0,
        "DETACHED_HIERARCHY": 1.0,
    }

    golden_str = json.dumps(model, separators=(",", ":"), ensure_ascii=False)
    candidates: List[Tuple[str, str, Dict[str, Any]]] = []

    # Collect bones with cubes
    cube_bones = [(bi, b) for bi, b in enumerate(bones) if (b.get("cubes") or [])]

    # 1. AABB_INTERSECTION (shift second bone's cube into first bone's cube + inward shifts)
    if len(cube_bones) >= 2:
        b0_idx, b0 = cube_bones[0]
        b1_idx, b1 = cube_bones[1]
        c0 = b0["cubes"][0]
        o0, s0 = c0["origin"], c0["size"]
        for d in INWARD_SHIFTS:
            m = copy.deepcopy(model)
            c1 = m["minecraft:geometry"][0]["bones"][b1_idx]["cubes"][0]
            c1["origin"] = [float(o0[0]) + float(s0[0]) - d, float(o0[1]), float(o0[2])]
            candidates.append(("AABB_INTERSECTION", f"inward_shift_{d}", m))

    # 2. COPLANAR_Z_FIGHT: flush (0.0) / sub-threshold shimmer (0.0002) / centerline collapse, gated at 0.5x, 1.0x, 2.0x
    if len(cube_bones) >= 2:
        for _pat, tag, m in inject_coplanar_z_fight(model, bone_a=cube_bones[0][0], bone_b=cube_bones[1][0]):
            candidates.append(("COPLANAR_Z_FIGHT", tag, m))
        if factors.get("COPLANAR_Z_FIGHT", 1.0) > 1.0:
            extra_pairs = [(i, j) for (i, _a) in cube_bones for (j, _b) in cube_bones
                           if i != j and (i, j) != (cube_bones[0][0], cube_bones[1][0])][:MAX_EXTRA_PAIRS]
            for ai, bj in extra_pairs:
                for _pat, tag, m in inject_coplanar_z_fight(model, bone_a=ai, bone_b=bj):
                    candidates.append(("COPLANAR_Z_FIGHT", f"{tag}@{ai}-{bj}", m))

    # 3. VIEWPORT_BOUNDS_CLIP: Subtype A (UV canvas overflow) + Subtype B (render-box / scale clip)
    if cube_bones:
        b0_idx, _ = cube_bones[0]
        for subtype, tag, m in inject_viewport_bounds_clip(model, bone_index=b0_idx):
            candidates.append(("VIEWPORT_BOUNDS_CLIP", f"{tag}", m))
        if factors.get("VIEWPORT_BOUNDS_CLIP", 1.0) > 1.0:
            for bi, _b in cube_bones[1:1 + MAX_EXTRA_PAIRS]:
                for _subtype, tag, m in inject_viewport_bounds_clip(model, bone_index=bi):
                    candidates.append(("VIEWPORT_BOUNDS_CLIP", f"{tag}@{bi}", m))

    # 4. DETACHED_HIERARCHY (translate child/second bone cube +2.5..+5.0 units off support)
    if len(cube_bones) >= 2:
        b1_idx, _ = cube_bones[1]
        for off in DETACH_OFFSETS:
            m = copy.deepcopy(model)
            c1 = m["minecraft:geometry"][0]["bones"][b1_idx]["cubes"][0]
            o1 = c1["origin"]
            c1["origin"] = [float(o1[0]), float(o1[1]) + 20.0 + off, float(o1[2])]
            candidates.append(("DETACHED_HIERARCHY", f"detach_{off}", m))

    # 5. UV_BLEED_OVERLAP (collide two cube UVs on same origin)
    if len(cube_bones) >= 2:
        b0_idx, _ = cube_bones[0]
        b1_idx, _ = cube_bones[1]
        u0 = model["minecraft:geometry"][0]["bones"][b0_idx]["cubes"][0].get("uv", [0, 0])
        m = copy.deepcopy(model)
        m["minecraft:geometry"][0]["bones"][b1_idx]["cubes"][0]["uv"] = list(u0) if isinstance(u0, list) else [0, 0]
        candidates.append(("UV_BLEED_OVERLAP", "uv_overlap", m))

    # 6. MIRROR_INFLATE_TRAP (negative inflate and mirror=true)
    if cube_bones:
        b0_idx, _ = cube_bones[0]
        m_inf = copy.deepcopy(model)
        m_inf["minecraft:geometry"][0]["bones"][b0_idx]["cubes"][0]["inflate"] = -0.5
        candidates.append(("MIRROR_INFLATE_TRAP", "negative_inflate", m_inf))
        m_mir = copy.deepcopy(model)
        m_mir["minecraft:geometry"][0]["bones"][b0_idx]["cubes"][0]["mirror"] = True
        candidates.append(("MIRROR_INFLATE_TRAP", "mirror_flip", m_mir))

    # 7. PBR_MISSING_COLOR & MERS_CHANNEL_OUT_OF_RANGE
    candidates.append(("PBR_MISSING_COLOR", "missing_color_png", {"format_version": "1.21.30", "minecraft:texture_set": {"metalness_emissive_roughness": "tex_mers"}}))
    candidates.append(("MERS_CHANNEL_OUT_OF_RANGE", "mers_oob", {"format_version": "1.21.30", "minecraft:texture_set": {"color": "tex", "metalness_emissive_roughness": "tex_mers"}, "_mers_meta": {"out_of_range": True}}))

    # 8. Battery E: HIERARCHY_CYCLE_OR_ORPHAN, PIVOT_SOCKET_DETACH, COMPOUND_KINEMATIC_CLIP, MOLANG_QUERY_OR_LINK_BROKEN
    if len(cube_bones) >= 2:
        b1_idx, b1 = cube_bones[1]
        m_cyc = copy.deepcopy(model)
        m_cyc["minecraft:geometry"][0]["bones"][b1_idx]["parent"] = "nonexistent_parent_bone"
        candidates.append(("HIERARCHY_CYCLE_OR_ORPHAN", "orphan_parent", m_cyc))

        m_piv = copy.deepcopy(model)
        m_piv["minecraft:geometry"][0]["bones"][b1_idx]["pivot"] = [0.0, 99.0, 0.0]
        candidates.append(("PIVOT_SOCKET_DETACH", "detached_pivot", m_piv))

    bname0 = str(bones[0].get("name") or "body") if bones else "body"
    candidates.append(("COMPOUND_KINEMATIC_CLIP", "extreme_keyframe", {
        "format_version": "1.8.0",
        "animations": {"animation.mob.walk": {"bones": {bname0: {"rotation": {"0.0": [135.0, 0.0, 0.0]}}}}},
    }))
    candidates.append(("MOLANG_QUERY_OR_LINK_BROKEN", "unbalanced_molang", {
        "format_version": "1.8.0",
        "animations": {"animation.mob.walk": {"bones": {bname0: {"rotation": {"0.0": ["math.sin(q.anim_time * 360", 0.0, 0.0]}}}}},
    }))
    candidates.append(("DANGLING_RESOURCE_REF", "dangling_geo_and_tex", {
        "format_version": "1.10.0",
        "minecraft:client_entity": {"description": {"identifier": "forge:mutated_mob", "geometry": {"default": "geometry.missing_body"}, "textures": {"default": "textures/entity/missing_tex"}}},
    }))
    candidates.append(("BROKEN_ENTITY_BRIDGE", "mismatched_bp_rp_identifier", {
        "format_version": "1.16.0",
        "minecraft:entity": {"description": {"identifier": "forge:mutated_mob_bp"}},
        "minecraft:client_entity": {"description": {"identifier": "forge:mutated_mob_rp"}},
    }))
    candidates.append(("RENDER_CONTROLLER_MISMATCH", "undeclared_rc_geometry_key", {
        "format_version": "1.10.0",
        "minecraft:client_entity": {"description": {"identifier": "forge:mutated_mob", "geometry": {"default": "geometry.body"}, "textures": {"default": "textures/entity/body"}}},
        "render_controllers": {"controller.render.mutated_mob": {"geometry": ["Geometry.ghost_arm"], "textures": ["Texture.default"]}},
    }))
    candidates.append(("SCRIPT_OR_ITEM_REF_ORPHAN", "orphan_item_icon_ref", {
        "format_version": "1.20.50",
        "minecraft:item": {"description": {"identifier": "forge:mutated_item"}, "components": {"minecraft:icon": {"textures": {"default": "forge_orphan_icon"}}}},
        "_item_texture_atlas": {"forge_valid_icon": {"textures": "textures/items/valid"}},
    }))

    accepted: List[Dict[str, Any]] = []
    clean_som_path = ""
    if render_som:
        try:
            from bedrock_forge_2 import render as bf2_render
            sdir = som_dir or (REPO_ROOT / "data" / "som")
            sdir.mkdir(parents=True, exist_ok=True)
            stem = Path(target_file).stem.replace(".geo", "")
            cpath = sdir / f"{stem}_clean.png"
            bf2_render.render_sheet(model, cpath)
            som_pins.annotate_som_pins(model, cpath)  # numbered pins matching the [SoM #ID -> Bone Name] legend
            clean_som_path = str(cpath)
        except Exception:
            clean_som_path = ""

    legend = som_pins.bone_legend(model)
    base_verified: Dict[str, int] = {}   # verified primary variants per oversampled code
    extra_taken: Dict[str, int] = {}
    for code, tag, mutated in candidates:
        ok_fail, detail = _verify_mutation_gate(mutated, code)
        if not ok_fail:
            continue
        if code in factors and factors[code] > 1.0:
            if "@" not in tag:
                base_verified[code] = base_verified.get(code, 0) + 1
            else:  # extra variant: only up to ceil(base * factor) - base
                allowed = int(math.ceil(base_verified.get(code, 0) * factors[code])) - base_verified.get(code, 0)
                if extra_taken.get(code, 0) >= allowed:
                    continue
                extra_taken[code] = extra_taken.get(code, 0) + 1
        bone = changed_bone(model, mutated)  # the real bone the mutation touched (what the Inspector must name)
        tkt = build_shop_ticket(
            layer="L3_VISUAL",
            gate="mutate_spatial",
            code=code,
            message=f"{detail} ({tag})",  # the tag keeps sibling mutations of one bone on distinct ticket ids
            engine="bedrock-forge-2",
            target_file=target_file,
            entity_or_bone=bone or tag,
            measured={"mutation": tag, "detail": detail},
            expected_bound="valid Bedrock geometry",
        )
        mut_som_path = ""
        mut_zoom_path = ""
        if render_som and clean_som_path:
            try:
                from bedrock_forge_2 import render as bf2_render
                sdir = som_dir or (REPO_ROOT / "data" / "som")
                mpath = sdir / f"mut-{tkt.ticket_id}_mutated.png"
                bf2_render.render_sheet(mutated, mpath)
                pins = som_pins.annotate_som_pins(mutated, mpath)
                mut_som_path = str(mpath)
                if crop_to_locus and mpath.is_file():
                    # 320x320 zoom centred on the defective bone's FRONT-view pin (falls back to the quadrant centre)
                    zpath = sdir / f"mut-{tkt.ticket_id}_zoom.png"
                    som_pins.zoom_crop(mpath, (pins.get(bone) or [None])[0], zpath)
                    mut_zoom_path = str(zpath)
            except Exception:
                mut_som_path = ""
                mut_zoom_path = ""
        prompt = remediation_messages(ticket_for_row({"shop_ticket": tkt.to_dict()}), fold_system=True)[0]["content"]
        w = round(0.85 * float(mults.get(code, 1.0)), 4)
        rec: Dict[str, Any] = {
            "id": f"mut-{tkt.ticket_id}",
            "prompt": prompt,
            "chosen": golden_str,
            "rejected": json.dumps(mutated, separators=(",", ":"), ensure_ascii=False),
            "tool_name": "model_validate",
            "error_code": code,
            "layer": "L3_VISUAL",
            "source": "counterfactual_mutator",
            "curriculum_weight": w,
            "dpo_beta": DPO_BETA_GATES,
            "shop_ticket": tkt.to_dict(),
        }
        if clean_som_path and mut_som_path:
            rec["clean_som_image"] = clean_som_path
            rec["mutated_som_image"] = mut_som_path
        if mut_zoom_path:
            rec["mutated_zoom_image"] = mut_zoom_path
        if bone and legend:
            rec["target_bone"] = bone
            rec["som_legend"] = legend
            rec["neutral_spec"] = neutral_spec_for_model(model, target_file)
        accepted.append(rec)
    return accepted


def discover_models(db_path: Path = RAG2_DB_PATH, projects_root: Optional[Path] = None) -> List[Tuple[str, Dict[str, Any]]]:
    """Golden Bedrock .geo.json models: forge2 project exports (first 10) plus pure_steel golden payloads (first 20)."""
    models: List[Tuple[str, Dict[str, Any]]] = []
    proot = projects_root or (Path.home() / "forge2_projects")
    if proot.is_dir():
        for geo_p in sorted(proot.glob("*/RP/models/entity/*.geo.json"))[:10]:
            try:
                models.append((geo_p.name, json.loads(geo_p.read_text(encoding="utf-8"))))
            except Exception:
                continue
    conn = ensure_rag2_db(db_path)
    try:
        rows = conn.execute("SELECT id, chosen_args_json FROM pure_steel LIMIT 20").fetchall()
        for pid, ch in rows:
            try:
                doc = json.loads(ch)
                if isinstance(doc, dict) and "minecraft:geometry" in doc:
                    models.append((f"{pid}.geo.json", doc))
            except Exception:
                continue
    finally:
        conn.close()
    return models


def mutate_bedrock_corpus(
    *,
    db_path: Path = RAG2_DB_PATH,
    projects_root: Optional[Path] = None,
    out_path: Optional[Path] = None,
    render_som: bool = False,
    som_dir: Optional[Path] = None,
    crop_to_locus: bool = False,
) -> Dict[str, Any]:
    """Discover golden Bedrock .geo.json models, generate counterfactual mutations, and append to pure_steel_dpo_gates.jsonl.

    Models named by the frozen eval holdout (`source_model` on its rows) are skipped entirely: a held-out rig never feeds training."""
    mults = latest_spatial_multipliers(db_path)
    from mule_protocol.export_bench import load_holdout_models
    held_models = load_holdout_models(REPO_ROOT / "data" / "eval_holdout.jsonl")
    models = [(n, m) for n, m in discover_models(db_path, projects_root) if n not in held_models]

    all_pairs: List[Dict[str, Any]] = []
    for name, model in models:
        all_pairs.extend(
            generate_mutations_for_geo(
                model,
                target_file=name,
                spatial_multipliers=mults,
                render_som=render_som,
                som_dir=som_dir,
                crop_to_locus=crop_to_locus or render_som,
            )
        )

    dpo_path = out_path or (REPO_ROOT / "data" / "pure_steel_dpo_gates.jsonl")
    dpo_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = set()
    if dpo_path.is_file():
        for ln in dpo_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    existing_ids.add(json.loads(ln).get("id"))
                except Exception:
                    pass
    from mule_protocol.export_bench import load_holdout_ids
    held = load_holdout_ids(REPO_ROOT / "data" / "eval_holdout.jsonl")  # leakage guard: a held-out id never reaches the training pool
    new_lines = [json.dumps(p, ensure_ascii=False) for p in all_pairs if p["id"] not in existing_ids and p["id"] not in held]
    if new_lines:
        with dpo_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(new_lines) + "\n")

    return {
        "ok": True,
        "engine": "bedrock",
        "models_scanned": len(models),
        "held_out_models_skipped": len(held_models),
        "mutations_generated": len(all_pairs),
        "appended": len(new_lines),
        "out_path": str(dpo_path),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bedrock Counterfactual Spatial Fault Injector.")
    parser.add_argument("--engine", default="bedrock", choices=["bedrock"])
    parser.add_argument("--db", default="")
    parser.add_argument("--projects-root", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--render-som", action="store_true", help="Render 2x2 SoM PNGs for clean & mutated rigs.")
    parser.add_argument("--crop-to-locus", action="store_true", help="Render zoomed-in close-up defect panels.")
    args = parser.parse_args(argv)

    res = mutate_bedrock_corpus(
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
        projects_root=Path(args.projects_root) if args.projects_root else None,
        out_path=Path(args.out) if args.out else None,
        render_som=args.render_som,
        crop_to_locus=args.crop_to_locus,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
