"""Numbered Set-of-Mark pins + [SoM #ID -> Bone Name] legend for the bedrock-forge-2 2x2 sheets.

The forge-2 renderer draws no per-bone pins, so they are drawn here from the SAME projection render_sheet uses
(bedrock_forge_2.render.VIEWS + its pad/top/scale maths, imported read-only). IDs are 1-based over the bones that own
cubes, in file order, so the legend can be rebuilt from the model alone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PAD, TOP = 28, 22  # render_sheet layout constants
VIEW_NAMES = ("FRONT", "SIDE", "TOP", "ISO")


def bone_legend(model: Dict[str, Any]) -> List[Dict[str, Any]]:
    geos = model.get("minecraft:geometry") or []
    bones = (geos[0].get("bones") if geos and isinstance(geos[0], dict) else None) or []
    out: List[Dict[str, Any]] = []
    for b in bones:
        if isinstance(b, dict) and (b.get("cubes") or []):
            out.append({"id": len(out) + 1, "bone": str(b.get("name") or f"bone_{len(out) + 1}")})
    return out


def neutral_spec_for_model(model: Dict[str, Any], target_file: str) -> Dict[str, Any]:
    """The blind, label-free asset spec shown to the Vision Inspector."""
    geos = model.get("minecraft:geometry") or []
    desc = (geos[0].get("description") if geos and isinstance(geos[0], dict) else None) or {}
    spec: Dict[str, Any] = {"stem": Path(target_file).stem.replace(".geo", ""), "kind": "entity",
                            "bone_count": len(bone_legend(model))}
    if desc.get("identifier"):
        spec["identifier"] = str(desc["identifier"])
    for k in ("texture_width", "texture_height"):
        if isinstance(desc.get(k), int):
            spec[k] = desc[k]
    return spec


def legend_lines(legend: List[Dict[str, Any]]) -> str:
    return "\n".join(f"[SoM #{e['id']} -> {e['bone']}]" for e in legend)


def pin_positions(model: Dict[str, Any], cell: int = 320) -> Dict[str, List[Tuple[float, float]]]:
    """bone name -> [(x, y) per view (FRONT, SIDE, TOP, ISO)] in sheet pixels (centroid of the bone's cube corners)."""
    from bedrock_forge_2.geometry import cube_world_corners, geometry_of
    from bedrock_forge_2.render import VIEWS

    rows = [(n, pts) for n, _, pts in cube_world_corners(geometry_of(model)) if pts]
    if not rows:
        return {}
    pins: Dict[str, List[Tuple[float, float]]] = {}
    for idx, proj in enumerate(VIEWS.values()):
        ox, oy = (idx % 2) * cell, (idx // 2) * cell
        allp = [proj(*c)[:2] for _, cs in rows for c in cs]
        x0, x1 = min(p[0] for p in allp), max(p[0] for p in allp)
        y0, y1 = min(p[1] for p in allp), max(p[1] for p in allp)
        scale = min((cell - 2 * PAD) / max(x1 - x0, 1e-6), (cell - 2 * PAD - TOP) / max(y1 - y0, 1e-6))
        by_bone: Dict[str, List[Tuple[float, float]]] = {}
        for name, cs in rows:
            by_bone.setdefault(str(name), []).extend(proj(*c)[:2] for c in cs)
        for name, pts in by_bone.items():
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            pins.setdefault(name, []).append((ox + PAD + (cx - x0) * scale, oy + PAD + TOP + (cy - y0) * scale))
    return pins


def annotate_som_pins(model: Dict[str, Any], sheet_path: Path, cell: int = 320) -> Dict[str, List[Tuple[float, float]]]:
    """Draw a numbered pin per bone in all four views of the sheet (in place); returns the pin positions."""
    from PIL import Image, ImageDraw, ImageFont

    pins = pin_positions(model, cell)
    ids = {e["bone"]: e["id"] for e in bone_legend(model)}
    with Image.open(sheet_path) as im:
        sheet = im.convert("RGB")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    r = 9
    for bone, pts in pins.items():
        n = ids.get(bone)
        if n is None:
            continue
        for x, y in pts:
            d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=(200, 0, 0), width=2)
            d.text((x - 3 * len(str(n)), y - 5), str(n), fill=(200, 0, 0), font=font)
    sheet.save(sheet_path)
    return pins


def zoom_crop(sheet_path: Path, pin_xy: Optional[Tuple[float, float]], out_path: Path, *, half: int = 80, size: int = 320,
              cell: int = 320) -> Path:
    """320x320 crop of the FRONT quadrant centred on `pin_xy` (the FRONT-view pin of the bone), nearest-neighbour upscaled."""
    from PIL import Image

    cx, cy = pin_xy if pin_xy else (cell / 2, cell / 2)
    cx = min(max(cx, half), cell - half)
    cy = min(max(cy, half), cell - half)
    with Image.open(sheet_path) as im:
        crop = im.convert("RGB").crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.resize((size, size), Image.NEAREST).save(out_path, format="PNG")
    return out_path
