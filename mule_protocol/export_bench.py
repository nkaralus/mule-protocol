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
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db  # noqa: E402
from mule import load_spec  # noqa: E402
from mule.prompt import build_messages  # noqa: E402
from mule_protocol.branch_policy import CAGED_WEIGHT, load_caged_keys  # noqa: E402
from mule_protocol.eval_adapter import latest_spatial_multipliers, raw_remediation_pass  # noqa: E402
from mule_protocol.ticket import UNIFIED_SPATIAL_CODES, map_spatial_fault_code  # noqa: E402
from mule_protocol.ticket_prompt import chatml, remediation_messages, ticket_for_row  # noqa: E402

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


VISION_ZOOM_SHARE = 0.5  # defect rows: half full 2x2 SoM sheets, half 320x320 locus zoom crops
VISION_BALANCED_DEFECTS = ("AABB_INTERSECTION", "COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "DETACHED_HIERARCHY")
VISION_CLEAN_SHARE = 0.15  # CLEAN negatives as a share of ALL vision rows


def load_holdout_ids(path: Path) -> set:
    """Every id in eval_holdout.jsonl (round1_clean ones included): never exported into a training dataset."""
    ids: set = set()
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            try:
                rid = json.loads(ln).get("id") if ln.strip() else None
            except (ValueError, AttributeError):
                continue
            if rid:
                ids.add(str(rid))
    return ids


def load_holdout_models(path: Path) -> set:
    """Source rig names (`source_model`) the frozen holdout was cut from: those rigs never feed a training pool."""
    out: set = set()
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            try:
                m = json.loads(ln).get("source_model") if ln.strip() else None
            except (ValueError, AttributeError):
                continue
            if m:
                out.add(str(m))
    return out


def cf_source_model(rec: Dict[str, Any]) -> str:
    """Golden rig a counterfactual row was cut from (shop_ticket.locus.target_file)."""
    try:
        return str(rec["shop_ticket"]["locus"]["target_file"])
    except (KeyError, TypeError):
        return ""


_PATCHABLE = ("COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "AABB_INTERSECTION", "DETACHED_HIERARCHY",
              "UV_BLEED_OVERLAP", "PIVOT_SOCKET_DETACH", "MIRROR_INFLATE_TRAP")
_WRONG_CODE_ORDER = ("COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "AABB_INTERSECTION", "DETACHED_HIERARCHY")


def remediate_counterfactual(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Rewrite a counterfactual row so chosen / rejected are one-line remediation patches (what eval_adapter scores),
    not full .geo.json files. Codes without a reference patch return None (the row is dropped, not mis-taught)."""
    from mule_protocol.eval_adapter import spatial_remediation

    code = str(rec.get("error_code") or "")
    if code not in _PATCHABLE:
        return None
    target = cf_source_model(rec)
    if not target:  # no ticket locus to patch (never true for mutator output): leave the row as it is
        return rec
    chosen = spatial_remediation(code, target)
    # rejected = the patch for a different fault on the same rig (valid JSON, wrong operation for this ticket)
    others = [c for c in _WRONG_CODE_ORDER if c != code]
    wrong = others[int(_stable(str(rec.get("id")))[:4], 16) % len(others)]
    return dict(rec, chosen=chosen, rejected=spatial_remediation(wrong, target), patch_format=True)


def synthetic_l1_dpo(held_ids: set) -> List[Dict[str, Any]]:
    """Schema-derived L1_SYNTAX / H_PARAM pairs for training (ids and ops disjoint from the holdout's synthetic rows)."""
    from mule_protocol.eval_adapter import _synthetic_l1_rows

    out = []
    for r in _synthetic_l1_rows(999, set(held_ids)):
        ch = json.loads(r["chosen"])
        bad = dict(ch, code="GI_2", rule="retry the same call unchanged")
        out.append({**r, "rejected": json.dumps(bad, ensure_ascii=False)})
    return out


def _stable(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


_SHA_CACHE: Dict[str, str] = {}


def _img_sha(path: Any) -> str:
    """SHA-256 of an image file's bytes (cached); a missing file falls back to a hash of the path string."""
    key = str(path or "")
    if key not in _SHA_CACHE:
        try:
            _SHA_CACHE[key] = hashlib.sha256(Path(key).read_bytes()).hexdigest()
        except OSError:
            _SHA_CACHE[key] = "path:" + hashlib.sha256(key.encode("utf-8")).hexdigest()
    return _SHA_CACHE[key]


def _clean_zoom_path(clean_img: str, bone: str) -> Path:
    p = Path(clean_img)
    return p.with_name(f"{p.stem}_{bone}_zoom.png")


def _defect_visible(r: Dict[str, Any], view: str) -> bool:
    """False when the mutation leaves the render unchanged (e.g. a UV-only overflow): such a row would carry a REJECT
    label on pixels identical to a CLEAN image. Compared by SHA-256 against the matching clean sheet / clean bone zoom."""
    if view == "sheet":
        return bool(r.get("mutated_som_image")) and _img_sha(r["mutated_som_image"]) != _img_sha(r.get("clean_som_image"))
    z = r.get("mutated_zoom_image")
    if not z:
        return False
    cz = _clean_zoom_path(str(r.get("clean_som_image")), str(r.get("target_bone")))
    return not cz.is_file() or _img_sha(z) != _img_sha(cz)


def _holdout_tail(out: List[Dict[str, Any]], frac: float = 0.15) -> List[Dict[str, Any]]:
    """Order rows so the file's last round(n * frac) rows (the held-out tail eval / Gauntlet use) are a class-spread
    sample. With every image SHA-256 unique across the file, the train head and the tail share no image hash."""
    n_h = max(1, int(round(len(out) * frac)))
    by_cls: Dict[str, List[Dict[str, Any]]] = {}
    for r in out:
        by_cls.setdefault(str(r.get("error_code") or "CLEAN"), []).append(r)
    tail: List[Dict[str, Any]] = []
    classes = sorted(by_cls)
    while len(tail) < n_h and any(by_cls.values()):
        for c in classes:
            if by_cls[c] and len(tail) < n_h:
                tail.append(by_cls[c].pop())
    taken = {id(r) for r in tail}
    return [r for r in out if id(r) not in taken] + tail


def build_vision_records(
    gate_rows: List[Dict[str, Any]], *, seed: int = 20261214, zoom_share: float = VISION_ZOOM_SHARE,
    clean_share: float = VISION_CLEAN_SHARE, balance: bool = True,
) -> Dict[str, Any]:
    """pure_steel_vision_sft.jsonl rows: 50% full 2x2 sheets / 50% 320x320 zoom crops, ~15% CLEAN negatives.

    Defect rows come from counterfactual records that carry a real target bone + [SoM #ID -> Bone Name] legend and
    both images. Each defect record is used once, as a sheet or as a zoom. CLEAN rows (APPROVE / CLEAN / bone "none")
    are drawn from the clean sheets, split the same 50/50 between sheets and zoom crops of single bones.
    With `balance` (default) and all four defect classes in VISION_BALANCED_DEFECTS present, the set is class-balanced: each
    of the 5 outcomes (those 4 + CLEAN) gets exactly k rows (20% each, k = the rarest defect class's record count), each
    class split evenly between sheets and zoom crops; defect codes outside the 5 are left out. With a class missing it
    falls back to the legacy shares (`balanced` is False in the result).
    The result is shuffled with a fixed seed because the trainer and eval hold out the file's last 15%.
    """
    from mule_protocol.eval_adapter import build_blind_vision_prompt, vision_prompt_text
    from mule_protocol import som_pins

    spec = load_spec()
    usable = [r for r in gate_rows if r.get("mutated_som_image") and r.get("clean_som_image")
              and r.get("som_legend") and r.get("target_bone")]
    usable.sort(key=lambda r: _stable(str(r.get("id"))))
    zoomable = [r for r in usable if r.get("mutated_zoom_image")]
    n_zoom = min(len(zoomable), int(len(usable) * zoom_share))
    zoom_ids = {r["id"] for r in zoomable[:n_zoom]}
    sheets = [r for r in usable if r["id"] not in zoom_ids]
    if n_zoom:  # exact split: trim the larger side
        sheets = sheets[:n_zoom]
    chosen_rows = [(r, "zoom") for r in usable if r["id"] in zoom_ids] + [(r, "sheet") for r in sheets]
    by_code = {c: [r for r in usable if r.get("error_code") == c] for c in VISION_BALANCED_DEFECTS}
    balanced = bool(balance) and all(by_code.values())
    balanced_k = 0
    if balanced:
        picked: Dict[str, List[Tuple[Dict[str, Any], str]]] = {}
        seen_hash: set = set()
        for code in VISION_BALANCED_DEFECTS:  # `usable` is stable-sorted: the same records per class on every run
            order: List[Tuple[Dict[str, Any], str]] = []
            for i, r in enumerate(by_code[code]):  # alternate zoom / sheet by record index; fall back to the visible view
                views = ["zoom", "sheet"] if i % 2 == 0 else ["sheet", "zoom"]
                for view in views:
                    if view == "zoom" and not r.get("mutated_zoom_image"):
                        continue
                    if not _defect_visible(r, view):
                        continue
                    img_key = _img_sha(r["mutated_zoom_image"] if view == "zoom" else r["mutated_som_image"])
                    if img_key in seen_hash:  # one row per distinct image across the whole file
                        continue
                    seen_hash.add(img_key)
                    order.append((r, view))
                    break
            picked[code] = order
        balanced = all(picked.values())
        if balanced:
            balanced_k = min(len(v) for v in picked.values())
            chosen_rows = [c for code in VISION_BALANCED_DEFECTS for c in picked[code][:balanced_k]]

    out: List[Dict[str, Any]] = []

    def _row(rid: str, image: str, view: str, code: Optional[str], bone: Optional[str], legend: List[Dict[str, Any]],
             nspec: Dict[str, Any], clean: bool) -> Dict[str, Any]:
        blind = build_blind_vision_prompt(image, nspec, legend, view)
        answer = {"verdict": "APPROVE", "code": "CLEAN", "locus": {"entity_or_bone": "none"}} if clean else {
            "verdict": "REJECT", "code": code, "locus": {"entity_or_bone": bone}}
        return {
            "id": rid, "image": image, "view": view, "error_code": None if clean else code, "legend": legend,
            "neutral_spec": blind["neutral_spec"], "clean": clean,
            "messages": [{"role": "user", "content": vision_prompt_text(blind)},
                         {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}],
        }

    for r, view in chosen_rows:
        img = r["mutated_zoom_image"] if view == "zoom" else r["mutated_som_image"]
        nspec = r.get("neutral_spec") or {}
        out.append(_row(f"vis-rej-{view}-{r['id']}", img, view, r.get("error_code"), r["target_bone"],
                        r["som_legend"], nspec, False))

    n_defect = len(out)
    n_clean = max(1, int(round(n_defect * clean_share / (1.0 - clean_share)))) if n_defect else 0  # always >= 1 negative
    if balanced:
        n_clean = balanced_k  # CLEAN is the 5th class: as many rows as each defect class
    clean_models: Dict[str, Dict[str, Any]] = {}
    for r in usable:  # one golden model per clean sheet
        if r["clean_som_image"] not in clean_models:
            try:
                clean_models[r["clean_som_image"]] = json.loads(r.get("chosen") or "")
            except ValueError:
                continue
    clean_pool = sorted(clean_models.items(), key=lambda kv: _stable(kv[0]))
    sheet_pool, zoom_pool = [], []
    gate_legend: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Any]]] = {}
    for r in usable:  # fallback: the clean sheet's own bone legend + blind spec as carried by its counterfactual rows
        gate_legend.setdefault(r["clean_som_image"], (r["som_legend"], r.get("neutral_spec") or {}))
    for img in sorted(gate_legend, key=_stable):
        clean_models.setdefault(img, {})
    clean_pool = sorted(clean_models.items(), key=lambda kv: _stable(kv[0]))
    defect_hashes = {_img_sha(r["image"]) for r in out} if balanced else set()  # balanced set: no image under two labels
    for img, model in clean_pool:
        legend = som_pins.bone_legend(model)
        nspec = som_pins.neutral_spec_for_model(model, Path(img).name.replace("_clean.png", ".geo.json"))
        if not legend and img in gate_legend:  # `chosen` is a remediation patch, not a geo model: use the gate-row legend
            legend, nspec = gate_legend[img][0], gate_legend[img][1]
        if _img_sha(img) not in defect_hashes:
            sheet_pool.append((img, "sheet", legend, nspec))
        try:
            pins = som_pins.pin_positions(model)
        except Exception:
            pins = {}
        for e in legend:
            zp = Path(img).with_name(f"{Path(img).stem}_{e['bone']}_zoom.png")
            if not zp.is_file() and Path(img).is_file():
                som_pins.zoom_crop(Path(img), (pins.get(e["bone"]) or [None])[0], zp)
            if zp.is_file() and _img_sha(zp) not in defect_hashes:
                zoom_pool.append((str(zp), "zoom", legend, nspec))
    zoom_pool = sorted({_img_sha(z[0]): z for z in zoom_pool}.values(), key=lambda z: _stable(z[0]))  # distinct crops only
    n_clean_sheet = min(len(sheet_pool), n_clean // 2) if sheet_pool else 0
    n_clean_zoom = n_clean - n_clean_sheet if zoom_pool else 0
    n_clean_sheet = n_clean - n_clean_zoom if sheet_pool else 0
    clean_rows: List[Tuple[str, str, List[Dict[str, Any]], Dict[str, Any]]] = []
    if balanced:  # round-robin over rigs (sheet first, then bone zooms) so no single rig dominates the CLEAN class
        per_rig: Dict[str, List[Any]] = {}
        for item in sheet_pool + zoom_pool:
            per_rig.setdefault(str(item[3].get("stem") or item[0]), []).append(item)
        rr: List[Any] = []
        for rnd in range(max((len(v) for v in per_rig.values()), default=0)):
            rr.extend(per_rig[st][rnd] for st in sorted(per_rig) if rnd < len(per_rig[st]))
        clean_rows = [rr[i % len(rr)] for i in range(n_clean)] if rr else []
    else:
        for pool, k in ((sheet_pool, n_clean_sheet), (zoom_pool, n_clean_zoom)):
            for i in range(k):  # cycles only if fewer distinct clean images exist than negatives needed
                clean_rows.append(pool[i % len(pool)] + ())
    for i, (img, view, legend, nspec) in enumerate(clean_rows):
        out.append(_row(f"vis-clean-{view}-{i}-{_stable(img)[:8]}", img, view, None, None, legend, nspec, True))

    random.Random(seed).shuffle(out)
    if balanced:
        out = _holdout_tail(out)
    n_clean_out = sum(1 for r in out if r["clean"])
    return {
        "records": out, "defect_count": n_defect, "clean_count": n_clean_out,
        "sheet_defects": sum(1 for r in out if not r["clean"] and r["view"] == "sheet"),
        "zoom_defects": sum(1 for r in out if not r["clean"] and r["view"] == "zoom"),
        "clean_distinct_images": len({r["image"] for r in out if r["clean"]}),
        "zoom_unavailable": bool(usable) and not zoomable,
        "balanced": balanced,
        "class_counts": {c: sum(1 for r in out if r["error_code"] == c) for c in VISION_BALANCED_DEFECTS}
                        | {"CLEAN": n_clean_out},
    }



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
    holdout_path: Optional[Path] = None,
    synthetic_l1: bool = False,
    vision_balance: bool = True,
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
    # Leakage guard: no eval_holdout.jsonl id (round1_clean ones included) may reach any training dataset.
    held_ids = load_holdout_ids(holdout_path or (odir / "eval_holdout.jsonl"))
    held_models = load_holdout_models(holdout_path or (odir / "eval_holdout.jsonl"))  # rigs the 64-row holdout was cut from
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

    pure_rows = [r for r in pure_rows if r[0] not in held_ids]
    bloom_dpo_rows = [r for r in bloom_dpo_rows if r[0] not in held_ids]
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
        answer = ch_json if (ch_json and ch_json != "{}") else (working or "{}")
        # the prompt is the mule.shop_ticket/v1 itself (same text eval_holdout.jsonl and live Rung 1 use)
        ticket = ticket_for_row({"rejected": rej_json, "chosen": answer, "layer": layer, "gate": gate,
                                 "tool_name": tool, "error_code": ecode})
        gemma_msgs = remediation_messages(ticket, fold_system=True)
        qwen_msgs = remediation_messages(ticket, fold_system=False)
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
            "qwen_chatml": chatml(qwen_msgs + [{"role": "assistant", "content": assistant_text}]),
            "prompt_schema": ticket["schema"],
            "chosen": answer,
            "rejected": rej_json,
        })

    sft_records = apply_l1_cap(sft_records, L1_MAX_SHARE)

    syntax_records: List[Dict[str, Any]] = []
    gate_records: List[Dict[str, Any]] = []
    seen_ids = set()

    dpo_skipped_non_patch: List[str] = []

    def _add_dpo(rid: str, tool: str, ecode: str, rule: str, rej: str, ch: str, afam: str, bfam: str, ifam: str, src: str = "") -> None:
        if rid in seen_ids:
            return
        seen_ids.add(rid)
        if infer_layer(ecode) != "L1_SYNTAX" and (ch or "").strip() not in ("", "{}") and not raw_remediation_pass(ch):  # gate rows: chosen must be the remediation patch eval_adapter scores, never tool args / raw geo
            dpo_skipped_non_patch.append(rid)
            return
        layer = infer_layer(ecode)
        weight = compute_curriculum_weight(
            layer, ai_family=afam, builder_ai_family=bfam, inspector_ai_family=ifam,
            error_code=ecode, source=src, tool_branch=tool, caged_branches=caged_branches,
            spatial_multipliers=spatial_mults, flagship=rid in flagship_ids,
        )
        ticket = ticket_for_row({"rejected": rej, "chosen": ch, "layer": layer, "gate": "", "tool_name": tool,
                                 "error_code": ecode})
        prompt_msgs = remediation_messages(ticket, fold_system=True)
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
    cf_dropped_no_patch = 0
    seen_cf: set = set()
    if (keep_cf or round2_mix) and dpo_gate_path.is_file():
        for ln in dpo_gate_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(ln) if ln.strip() else None
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("source") == "counterfactual_mutator":
                key = counterfactual_key(rec)
                if key not in seen_cf and str(rec.get("id")) not in held_ids and cf_source_model(rec) not in held_models:
                    seen_cf.add(key)
                    if isinstance(rec.get("shop_ticket"), dict):  # old rows carried the slot-block prompt: re-render
                        rec["prompt"] = remediation_messages(ticket_for_row({"shop_ticket": rec["shop_ticket"]}),
                                                             fold_system=True)[0]["content"]
                    fixed = remediate_counterfactual(rec)  # chosen/rejected -> remediation patch JSON, never a raw geo file
                    if fixed is None:
                        cf_dropped_no_patch += 1
                        continue
                    existing_cf.append(fixed)
    cf_pool: List[Dict[str, Any]] = []
    for rec in existing_cf if round2_mix else []:
        scode = map_spatial_fault_code(str(rec.get("error_code") or ""))
        # 1.0 + 2.0 * miss_rate (latest adapter_eval_telemetry), replacing the mutator's 0.85x discount
        cf_pool.append(dict(rec, curriculum_weight=round(float(spatial_mults.get(scode, 1.0)), 4)))

    # Stage B vision dataset (pure_steel_vision_sft.jsonl): 50% 2x2 sheets / 50% locus zooms, ~15% CLEAN negatives.
    vision_path = odir / "pure_steel_vision_sft.jsonl"
    vision_src: List[Dict[str, Any]] = []
    seen_v: set = set()
    if dpo_gate_path.is_file():
        for ln in dpo_gate_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(ln) if ln.strip() else None
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("source") == "counterfactual_mutator" and str(rec.get("id")) not in held_ids and cf_source_model(rec) not in held_models:
                key = counterfactual_key(rec)
                if key not in seen_v:
                    seen_v.add(key)
                    vision_src.append(rec)
    vision = build_vision_records(vision_src, balance=vision_balance)
    vision_records = vision["records"]

    n_real_l1 = len(syntax_records)
    for r in (synthetic_l1_dpo(held_ids) if synthetic_l1 else []):
        _add_dpo(r["id"], r["tool_name"], "H_PARAM", "", r["rejected"], r["chosen"], "synthetic", "synthetic", "synthetic", "synthetic_l1")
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
        "vision_defect_count": vision["defect_count"],
        "vision_sheet_defects": vision["sheet_defects"],
        "vision_zoom_defects": vision["zoom_defects"],
        "vision_clean_count": vision["clean_count"],
        "vision_zoom_unavailable": vision["zoom_unavailable"],
        "vision_balanced": vision["balanced"],
        "vision_class_counts": vision["class_counts"],
        "holdout_ids_excluded": len(held_ids),
        "counterfactuals_dropped_no_patch": cf_dropped_no_patch,
        "dpo_real_skipped_non_patch": len(dpo_skipped_non_patch),
        "dpo_syntax_real_l1": n_real_l1,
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
    parser.add_argument("--rebuild-holdout64", action="store_true",
                        help="Rebuild data/eval_holdout.jsonl as 64 stratified rows (see eval_adapter.rebuild_holdout64) and exit.")
    parser.add_argument("--vision-balance", action=argparse.BooleanOptionalAction, default=True,
                        help="vision SFT: exactly 20%% rows per CLEAN/AABB/COPLANAR/VIEWPORT/DETACHED (default on; --no-vision-balance = legacy 15%% CLEAN mix)")
    parser.add_argument("--holdout", default="", help="eval_holdout.jsonl whose ids are excluded from every training set.")
    parser.add_argument("--synthetic-l1", action=argparse.BooleanOptionalAction, default=True,
                        help="Add schema-derived L1_SYNTAX / H_PARAM pairs to the syntax DPO file (default on; the real L1 rows sit in the holdout).")
    parser.add_argument("--reset-pool", action="store_true",
                        help="Wipe the counterfactual pool: overrides --preserve-counterfactuals.")
    args = parser.parse_args(argv)

    if args.rebuild_holdout64:
        from mule_protocol.eval_adapter import rebuild_holdout64
        print(json.dumps(rebuild_holdout64(), indent=2))
        return 0

    res = export_all(
        db_path=Path(args.db) if args.db else RAG2_DB_PATH,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        include_thought=args.include_thought,
        synthetic_l1=args.synthetic_l1,
        routing_path=Path(args.routing) if args.routing else None,
        round2_mix=args.round2_mix,
        real_share=args.real_share,
        preserve_counterfactuals=args.preserve_counterfactuals,
        reset_pool=args.reset_pool,
        holdout_path=Path(args.holdout) if args.holdout else None,
        vision_balance=args.vision_balance,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
