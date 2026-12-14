"""Canonical mule.shop_ticket/v1 rejection gauge and Scrapyard emitter."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402

SCHEMA_VERSION = "mule.shop_ticket/v1"
VALID_LAYERS = ("L1_SYNTAX", "L2_GATE", "L3_VISUAL", "L4_RUNTIME_FIXTURE")
UNIFIED_SPATIAL_CODES = (
    "AABB_INTERSECTION",
    "COPLANAR_Z_FIGHT",
    "VIEWPORT_BOUNDS_CLIP",
    "DETACHED_HIERARCHY",
)
# Cross-add-on load-order conflicts (two packs in one world) and Bedrock keyframe animation faults. They are canonical
# fault codes for map_spatial_fault_code but stay out of UNIFIED_SPATIAL_CODES: that tuple is the fixed 4-column
# adapter_eval_telemetry / holdout-stratification schema for rig geometry.
CROSS_ADDON_CODES = (
    "DUPLICATE_IDENTIFIER",
    "TEXTURE_KEY_COLLISION",
    "MISSING_TEXTURE_SET_COLOR",
    "MANIFEST_UUID_COLLISION",
    "SCRIPT_API_MISMATCH",
)
ANIMATION_CODES = (
    "ANIMATION_KEYFRAME_INVALID",
    "ANIMATION_GIMBAL_LOCK",
    "ANIMATION_POSE_COLLISION",
)
CANONICAL_FAULT_CODES = UNIFIED_SPATIAL_CODES + CROSS_ADDON_CODES + ANIMATION_CODES
_CANONICAL_ALIASES = {
    "DUPLICATE_ID": "DUPLICATE_IDENTIFIER", "IDENTIFIER_COLLISION": "DUPLICATE_IDENTIFIER",
    "DUPLICATE_ENTITY_IDENTIFIER": "DUPLICATE_IDENTIFIER", "DUPLICATE_ITEM_IDENTIFIER": "DUPLICATE_IDENTIFIER",
    "TEXTURE_SHORTNAME_COLLISION": "TEXTURE_KEY_COLLISION", "TEXTURE_KEY_CONFLICT": "TEXTURE_KEY_COLLISION",
    "TEXTURE_SET_COLOR_MISSING": "MISSING_TEXTURE_SET_COLOR", "PBR_MISSING_COLOR_REF": "MISSING_TEXTURE_SET_COLOR",
    "UUID_COLLISION": "MANIFEST_UUID_COLLISION", "DUPLICATE_UUID": "MANIFEST_UUID_COLLISION",
    "MANIFEST_UUID_DUPLICATE": "MANIFEST_UUID_COLLISION",
    "SCRIPT_API_VERSION_MISMATCH": "SCRIPT_API_MISMATCH", "SCRIPT_MODULE_VERSION_MISMATCH": "SCRIPT_API_MISMATCH",
    "KEYFRAME_INVALID": "ANIMATION_KEYFRAME_INVALID", "INVALID_KEYFRAME": "ANIMATION_KEYFRAME_INVALID",
    "GIMBAL_LOCK": "ANIMATION_GIMBAL_LOCK", "EULER_GIMBAL_LOCK": "ANIMATION_GIMBAL_LOCK",
    "POSE_COLLISION": "ANIMATION_POSE_COLLISION", "ANIMATION_BONE_COLLISION": "ANIMATION_POSE_COLLISION",
}
KINEMATIC_MOLANG_CODES = (
    "HIERARCHY_CYCLE_OR_ORPHAN",
    "PIVOT_SOCKET_DETACH",
    "COMPOUND_KINEMATIC_CLIP",
    "MOLANG_QUERY_OR_LINK_BROKEN",
)

CROSS_FILE_REF_CODES = (
    "DANGLING_RESOURCE_REF",
    "BROKEN_ENTITY_BRIDGE",
    "RENDER_CONTROLLER_MISMATCH",
    "SCRIPT_OR_ITEM_REF_ORPHAN",
)
TICKET_STATUSES = ("OPEN", "PATCHED", "DUAL_VERIFIED", "PURE_STEEL", "QUARANTINED")


def map_spatial_fault_code(raw_code: str, message: str = "") -> str:
    """Map engine-specific Bedrock/subnetbus/Godot fault codes to the 4 unified spatial codes, or to a canonical
    cross-add-on / keyframe-animation code when the raw code names one exactly (or by alias)."""
    exact = _CANONICAL_ALIASES.get(str(raw_code or "").strip().upper(), str(raw_code or "").strip().upper())
    if exact in CROSS_ADDON_CODES or exact in ANIMATION_CODES:  # exact (alias-folded) codes first: no substring guessing
        return exact
    blob = f"{raw_code} {message}".lower()
    if any(k in blob for k in ("z_fight", "z-fight", "coplanar", "z_index", "coplanar_z_fight")):
        return "COPLANAR_Z_FIGHT"
    if any(k in blob for k in ("solid_overlap", "aabb_intersection", "interpenetr", "penetrat", "tunnel", "collide")):
        return "AABB_INTERSECTION"
    if any(k in blob for k in ("viewport", "camera", "clamp", "uv", "bound", "scale_bound", "viewport_bounds_clip")):
        return "VIEWPORT_BOUNDS_CLIP"
    if any(k in blob for k in ("floating", "detached", "missing parent", "uncommitted", "orphan", "drift", "stop_decay", "detached_hierarchy")):
        return "DETACHED_HIERARCHY"
    return raw_code or "DETACHED_HIERARCHY"


@dataclass
class StateAnchor:
    engine: str = "bedrock-forge-2"
    base_revision: int = 0
    scene_sha256: str = ""
    model_fingerprint: str = ""


@dataclass
class FaultInfo:
    layer: str
    gate: str
    code: str
    severity: str = "ERROR"
    message: str = ""

    def __post_init__(self) -> None:
        if self.layer not in VALID_LAYERS:
            raise ValueError(f"fault.layer must be one of {VALID_LAYERS}, got {self.layer!r}")


@dataclass
class LocusInfo:
    target_file: str = ""
    node_ip: str = ""
    entity_or_bone: str = ""
    measured: Any = None
    expected_bound: Any = None


@dataclass
class RemediationInfo:
    computed_valid_patch: Optional[Dict[str, Any]] = None
    top_rag_recipes: List[Dict[str, Any]] = field(default_factory=list)
    next_tool_hint: str = ""


@dataclass
class ShopTicket:
    ticket_id: str
    state_anchor: StateAnchor
    fault: FaultInfo
    locus: LocusInfo
    remediation: RemediationInfo
    schema: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


def _lookup_top_recipes(query: str, db_path: Path = RAG2_DB_PATH, limit: int = 3) -> List[Dict[str, Any]]:
    try:
        from mule_protocol.smelt import query_rag_recipes
        return query_rag_recipes(query, db_path=db_path, limit=limit)
    except Exception:
        return []


def make_ticket_id(layer: str, code: str, entity_or_bone: str, target_file: str, message: str) -> str:
    raw = f"{layer}|{code}|{entity_or_bone}|{target_file}|{message[:160]}"
    return "tkt-" + hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


def build_shop_ticket(
    *,
    layer: str,
    gate: str,
    code: str,
    message: str,
    severity: str = "ERROR",
    engine: str = "bedrock-forge-2",
    base_revision: int = 0,
    scene_sha256: str = "",
    model_fingerprint: str = "",
    target_file: str = "",
    node_ip: str = "",
    entity_or_bone: str = "",
    measured: Any = None,
    expected_bound: Any = None,
    computed_valid_patch: Optional[Dict[str, Any]] = None,
    top_rag_recipes: Optional[List[Dict[str, Any]]] = None,
    next_tool_hint: str = "",
    db_path: Path = RAG2_DB_PATH,
) -> ShopTicket:
    recipes = top_rag_recipes if top_rag_recipes is not None else _lookup_top_recipes(f"{gate} {code} {message}", db_path=db_path, limit=3)
    tid = make_ticket_id(layer, code, entity_or_bone, target_file, message)
    return ShopTicket(
        ticket_id=tid,
        state_anchor=StateAnchor(
            engine=engine,
            base_revision=int(base_revision or 0),
            scene_sha256=str(scene_sha256 or ""),
            model_fingerprint=str(model_fingerprint or ""),
        ),
        fault=FaultInfo(
            layer=layer,
            gate=gate,
            code=code,
            severity=severity,
            message=message[:600],
        ),
        locus=LocusInfo(
            target_file=target_file,
            node_ip=node_ip,
            entity_or_bone=entity_or_bone,
            measured=measured,
            expected_bound=expected_bound,
        ),
        remediation=RemediationInfo(
            computed_valid_patch=computed_valid_patch,
            top_rag_recipes=recipes[:3],
            next_tool_hint=next_tool_hint,
        ),
    )


def emit_shop_ticket(
    *,
    layer: str,
    gate: str,
    code: str,
    message: str,
    severity: str = "ERROR",
    engine: str = "bedrock-forge-2",
    base_revision: int = 0,
    scene_sha256: str = "",
    model_fingerprint: str = "",
    target_file: str = "",
    node_ip: str = "",
    entity_or_bone: str = "",
    measured: Any = None,
    expected_bound: Any = None,
    computed_valid_patch: Optional[Dict[str, Any]] = None,
    next_tool_hint: str = "",
    ai_family: str = "antigravity",
    session_id: str = "shop_ticket",
    repo_path: str = "",
    tool_name: str = "",
    scrapyard_dir: Optional[Path] = None,
    db_path: Path = RAG2_DB_PATH,
) -> ShopTicket:
    """Build a ShopTicket, attach top-3 rag_recipes_fts matches, and emit a TRAP into scrapyard JSONL + SQLite."""
    ticket = build_shop_ticket(
        layer=layer,
        gate=gate,
        code=code,
        message=message,
        severity=severity,
        engine=engine,
        base_revision=base_revision,
        scene_sha256=scene_sha256,
        model_fingerprint=model_fingerprint,
        target_file=target_file,
        node_ip=node_ip,
        entity_or_bone=entity_or_bone,
        measured=measured,
        expected_bound=expected_bound,
        computed_valid_patch=computed_valid_patch,
        next_tool_hint=next_tool_hint,
        db_path=db_path,
    )
    now = datetime.now(timezone.utc)
    tdict = ticket.to_dict()
    group_key = f"{entity_or_bone}:{code}" if entity_or_bone else code
    scrap_record = {
        "timestamp": now.isoformat(),
        "session_id": session_id,
        "ai_family": ai_family,
        "engine": engine,
        "repo_path": repo_path or target_file,
        "tool_name": tool_name or f"{gate}:{group_key}",
        "full_args": tdict,
        "base_revision": int(base_revision or 0),
        "scene_sha256": str(scene_sha256 or ""),
        "model_fingerprint": str(model_fingerprint or ""),
        "error_code": code,
        "error_detail": message[:600],
        "diff_summary": f"locus={group_key}",
        "outcome": "TRAP",
        "shop_ticket": tdict,
    }
    sdir = Path(scrapyard_dir) if scrapyard_dir is not None else (Path.home() / ".bedrock-forge-2" / "trajectories")
    try:
        sdir.mkdir(parents=True, exist_ok=True)
        spath = sdir / f"scrapyard_{now.strftime('%Y-%m-%d')}.jsonl"
        with spath.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(scrap_record, ensure_ascii=False) + "\n")
    except OSError:
        pass

    # Also write directly into RAG2 scrapyard table so smelt --replay and forge_guide see it immediately
    try:
        conn = ensure_rag2_db(db_path)
        try:
            rid = hashlib.sha256(f"{now.isoformat()}|{ticket.ticket_id}|{ai_family}".encode()).hexdigest()[:16]
            conn.execute(
                """INSERT OR IGNORE INTO scrapyard
                   (id, timestamp, session_id, ai_family, engine, repo_path, tool_name,
                    full_args_json, base_revision, scene_sha256, model_fingerprint,
                    error_code, error_detail, diff_summary, outcome, status, slag_reason, source_file)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'TRAP', 'raw', '', 'shop_ticket')""",
                (
                    rid, now.isoformat(), session_id, ai_family, engine,
                    repo_path or target_file, tool_name or f"{gate}:{group_key}",
                    json.dumps(tdict, ensure_ascii=False), int(base_revision or 0),
                    str(scene_sha256 or ""), str(model_fingerprint or ""),
                    code, message[:600], f"locus={group_key}",
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except sqlite3.Error:
        pass

    return ticket


def query_unfixed_issue_hunter_tickets(db_path: Path = RAG2_DB_PATH, limit: int = 5) -> List[Dict[str, Any]]:
    """Return top unfixed ai_family='issue_hunter' ShopTickets for forge_guide session startup."""
    conn = ensure_rag2_db(db_path)
    try:
        rows = conn.execute(
            """SELECT id, timestamp, repo_path, tool_name, error_code, error_detail, full_args_json
               FROM scrapyard
               WHERE ai_family = 'issue_hunter' AND outcome = 'TRAP' AND status IN ('raw', 'bloomed')
               ORDER BY timestamp DESC LIMIT ?""",
            (max(1, min(int(limit), 20)),),
        ).fetchall()
        out = []
        for rid, ts, repo, tool, ecode, edetail, args_json in rows:
            try:
                ticket = json.loads(args_json)
            except json.JSONDecodeError:
                ticket = {}
            out.append({
                "id": rid,
                "timestamp": ts,
                "repo_path": repo,
                "tool_name": tool,
                "error_code": ecode,
                "error_detail": edetail,
                "shop_ticket": ticket,
            })
        return out
    finally:
        conn.close()


def synthesize_patch_from_ticket(ticket: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Deterministically compute an exact JSON/geometry patch from ShopTicket.locus deltas (0 LLM tokens)."""
    if not isinstance(ticket, dict):
        return None
    rem = ticket.get("remediation") or {}
    if isinstance(rem.get("computed_valid_patch"), dict) and rem["computed_valid_patch"]:
        return dict(rem["computed_valid_patch"])

    fault = ticket.get("fault") or {}
    locus = ticket.get("locus") or {}
    raw_code = str(fault.get("code") or "")
    msg = str(fault.get("message") or "")
    target = str(locus.get("entity_or_bone") or "")
    measured = locus.get("measured")
    expected = locus.get("expected_bound")

    if raw_code == "ORPHAN_TEMP_FILE":
        return {"action": "fs_cleanup", "op": "unlink_orphan_temp", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "ORPHAN_TEMP_FILE"}

    if raw_code == "Z_FIGHTING":
        return {"action": "patch_rig", "op": "offset_coplanar_face", "target": target, "offset_px": 0.002, "delta": [0.0, 0.0, 0.002], "code": "Z_FIGHTING"}

    if raw_code == "PBR_MISSING_COLOR" or "pbr_missing_color" in raw_code.lower():
        return {"action": "paint_pbr", "op": "ship_color_png", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "PBR_MISSING_COLOR"}

    if raw_code == "MERS_CHANNEL_OUT_OF_RANGE" or "mers_channel" in raw_code.lower():
        return {"action": "paint_pbr", "op": "normalize_mers_channels", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "MERS_CHANNEL_OUT_OF_RANGE", "bounds": [0, 255]}

    if raw_code == "UV_BLEED_OVERLAP" or "uv_bleed" in raw_code.lower():
        return {"action": "patch_rig", "op": "pack_uv_islands", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "UV_BLEED_OVERLAP", "margin_px": 1}

    if raw_code == "MIRROR_INFLATE_TRAP" or "mirror_inflate" in raw_code.lower():
        return {"action": "patch_rig", "op": "clear_mirror_and_clamp_inflate", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "MIRROR_INFLATE_TRAP", "mirror": False, "strip_mirror_if_inflated": True, "inflate_min": 0.0}

    if raw_code == "HIERARCHY_CYCLE_OR_ORPHAN" or "hierarchy_cycle" in raw_code.lower():
        return {"action": "patch_rig", "op": "reparent_bone", "target": target, "parent": "root", "code": "HIERARCHY_CYCLE_OR_ORPHAN"}

    if raw_code == "PIVOT_SOCKET_DETACH" or "pivot_socket" in raw_code.lower():
        anchor = [0.0, 0.0, 0.0]
        if isinstance(expected, dict) and isinstance(expected.get("parent_socket"), (list, tuple)):
            anchor = [float(x) for x in expected["parent_socket"][:3]]
        return {
            "action": "patch_rig",
            "op": "snap_pivot_to_socket",
            "target": target,
            "pivot": anchor,
            "coupled_aabb_check": True,
            "pose_angles_deg": [-180, -135, -90, -45, 0, 45, 90, 135, 180],
            "scale_factors": [0.5, 1.0, 2.0],
            "candidate_offsets": [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]],
            "code": "PIVOT_SOCKET_DETACH",
        }

    if raw_code == "COMPOUND_KINEMATIC_CLIP" or "kinematic_clip" in raw_code.lower():
        return {
            "action": "compile_animation",
            "op": "clamp_keyframe_rotations",
            "target": target,
            "bounds_deg": [-45.0, 45.0],
            "coupled_aabb_check": True,
            "pose_angles_deg": [-180, -135, -90, -45, 0, 45, 90, 135, 180],
            "scale_factors": [0.5, 1.0, 2.0],
            "candidate_bounds_deg": [[-85.0, 85.0], [-60.0, 60.0], [-45.0, 45.0], [-30.0, 30.0]],
            "code": "COMPOUND_KINEMATIC_CLIP",
        }

    if raw_code == "MOLANG_QUERY_OR_LINK_BROKEN" or "molang" in raw_code.lower():
        return {"action": "compile_entity", "op": "repair_molang_and_links", "target": target, "default_expr": "0.0", "code": "MOLANG_QUERY_OR_LINK_BROKEN"}
    if raw_code == "DANGLING_RESOURCE_REF" or "dangling_resource" in raw_code.lower():
        return {"action": "compile_entity", "op": "bind_dangling_resource_ref", "target": target, "code": "DANGLING_RESOURCE_REF"}
    if raw_code == "BROKEN_ENTITY_BRIDGE" or "entity_bridge" in raw_code.lower():
        return {"action": "compile_entity", "op": "align_bp_rp_entity_bridge", "target": target, "code": "BROKEN_ENTITY_BRIDGE"}
    if raw_code == "RENDER_CONTROLLER_MISMATCH" or "render_controller" in raw_code.lower():
        return {"action": "compile_entity", "op": "sync_render_controller_keys", "target": target, "code": "RENDER_CONTROLLER_MISMATCH"}
    if raw_code == "SCRIPT_OR_ITEM_REF_ORPHAN" or "item_ref_orphan" in raw_code.lower() or "script_or_item" in raw_code.lower():
        return {"action": "compile_entity", "op": "register_item_or_script_ref", "target": target, "code": "SCRIPT_OR_ITEM_REF_ORPHAN"}

    code = map_spatial_fault_code(raw_code, msg)

    if code == "AABB_INTERSECTION":
        overlap = 0.25
        axis = "x"
        if isinstance(measured, dict):
            if "overlap" in measured:
                overlap = abs(float(measured["overlap"]))
            elif "penetration" in measured:
                overlap = abs(float(measured["penetration"]))
            axis = str(measured.get("axis") or "x")
        shift = round(overlap + 0.05, 4)
        idx = {"x": 0, "y": 1, "z": 2}.get(axis.lower(), 0)
        delta = [0.0, 0.0, 0.0]
        delta[idx] = shift
        return {
            "action": "patch_rig",
            "op": "translate",
            "target": target,
            "code": code,
            "delta": delta,
            "separation_units": shift,
        }

    if code == "COPLANAR_Z_FIGHT":
        axis = "x"
        delta_px = 0.002
        if isinstance(measured, dict):
            axis = str(measured.get("axis") or "x")
            raw_d = abs(float(measured.get("delta_px") or 0.0))
            delta_px = max(0.002, round(0.002 - raw_d + 0.002, 4))
        idx = {"x": 0, "y": 1, "z": 2}.get(axis.lower(), 0)
        delta = [0.0, 0.0, 0.0]
        delta[idx] = delta_px
        return {
            "action": "patch_rig",
            "op": "translate",
            "target": target,
            "code": code,
            "delta": delta,
            "min_separation_px": 0.002,
        }

    if code == "VIEWPORT_BOUNDS_CLIP":
        tex_w, tex_h = 64, 64
        uv = [0, 0]
        size = [8, 8]
        if isinstance(expected, dict):
            tex_w = int(expected.get("texture_width") or expected.get("tex_w") or 64)
            tex_h = int(expected.get("texture_height") or expected.get("tex_h") or 64)
        if isinstance(measured, dict):
            if isinstance(measured.get("uv"), (list, tuple)) and len(measured["uv"]) >= 2:
                uv = [int(measured["uv"][0]), int(measured["uv"][1])]
            if isinstance(measured.get("size"), (list, tuple)) and len(measured["size"]) >= 2:
                size = [int(measured["size"][0]), int(measured["size"][1])]
        clamped_uv = [
            max(0, min(uv[0], max(0, tex_w - size[0]))),
            max(0, min(uv[1], max(0, tex_h - size[1]))),
        ]
        return {
            "action": "patch_rig",
            "op": "clamp_uv_bounds",
            "target": target,
            "code": code,
            "uv": clamped_uv,
            "bounds": [tex_w, tex_h],
        }

    if code == "DETACHED_HIERARCHY":
        parent_anchor = [0.0, 0.0, 0.0]
        if isinstance(expected, dict) and isinstance(expected.get("parent_support"), (list, tuple)):
            parent_anchor = [float(x) for x in expected["parent_support"][:3]]
        elif isinstance(measured, dict) and isinstance(measured.get("parent_origin"), (list, tuple)):
            parent_anchor = [float(x) for x in measured["parent_origin"][:3]]
        return {
            "action": "patch_rig",
            "op": "snap_to_parent",
            "target": target,
            "code": code,
            "origin": parent_anchor,
            "min_overlap_px": 0.5,
        }

    if raw_code == "ORPHAN_TEMP_FILE":
        return {"action": "fs_cleanup", "op": "unlink_orphan_temp", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "ORPHAN_TEMP_FILE"}

    if raw_code == "Z_FIGHTING":
        return {"action": "patch_rig", "op": "offset_coplanar_face", "target": target, "offset_px": 0.002, "delta": [0.0, 0.0, 0.002], "code": "Z_FIGHTING"}

    if raw_code == "PBR_MISSING_COLOR" or "pbr_missing_color" in raw_code.lower():
        return {"action": "paint_pbr", "op": "ship_color_png", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "PBR_MISSING_COLOR"}

    if raw_code == "MERS_CHANNEL_OUT_OF_RANGE" or "mers_channel" in raw_code.lower():
        return {"action": "paint_pbr", "op": "normalize_mers_channels", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "MERS_CHANNEL_OUT_OF_RANGE", "bounds": [0, 255]}

    if raw_code == "UV_BLEED_OVERLAP" or "uv_bleed" in raw_code.lower():
        return {"action": "patch_rig", "op": "pack_uv_islands", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "UV_BLEED_OVERLAP", "margin_px": 1}

    if raw_code == "MIRROR_INFLATE_TRAP" or "mirror_inflate" in raw_code.lower():
        return {"action": "patch_rig", "op": "clear_mirror_and_clamp_inflate", "target": target, "target_file": str(locus.get("target_file") or ""), "code": "MIRROR_INFLATE_TRAP", "mirror": False, "strip_mirror_if_inflated": True, "inflate_min": 0.0}

    return None
