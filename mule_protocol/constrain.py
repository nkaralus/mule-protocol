"""Round 3: per-session GBNF compiled at inference time from the ticket in front of the model.

`compile_session_gbnf(ticket, geo_json_path, bus_db_path, clamps_path)` returns a llama.cpp grammar for ONE
mule.shop_ticket/v1 remediation record (patch_rig | apply_guard) in which

  * `target` / `entity_or_bone` / `parent` can only be a bone that exists in the rig's `minecraft:geometry[*].bones[*].name`,
  * `target_file` can only be a file of the resolved Bedrock pack roots (forge-2 `resolve_pack_roots`, when importable),
  * `node_ip` can only be a node of the bus DB (`world_nodes.ip`, when available),
  * numeric slots carry role-scoped [min, max, step] bounds: temper_schema clamps (`min_pivot_clearance >= 0.05`, ...),
    the 0.005 Z-fight clearance step, and the UV canvas [0, tex_dim - span].

Generic (static) grammars stay in mule/constrain.py; this module only adds the session-exact layer. Numeric ranges
are compiled to exact digit grammars on the step grid (fixed decimals), not to loose number rules.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
BF2_SRC = REPO_ROOT.parent / "bedrock-forge-2" / "src"

__all__ = [
    "compile_session_gbnf", "compile_session_gbnf_report", "numeric_range_rule", "bones_from_geo",
    "ZFIGHT_STEP", "ZFIGHT_MAX_OFFSET", "OPEN_UPPER", "MAX_FILE_ENUM", "vision_response_gbnf",
]

ZFIGHT_STEP = 0.005          # Z-fight clearance grid: strictly above the 0.001 coplanar threshold
ZFIGHT_MAX_OFFSET = 1.0
OPEN_UPPER = 64.0            # stand-in upper bound for lower-bound-only clamps (units of the 64-px canvas)
MAX_FILE_ENUM = 400
MAX_BONE_ENUM = 400
DEFAULT_STEP = {"min_pivot_clearance": ZFIGHT_STEP}
CODE_ALIASES = {"COPLANAR_Z_FIGHT": ("Z_FIGHTING",), "VIEWPORT_BOUNDS_CLIP": ("SCALE_BOUND_FAIL",)}


def _code_family(code: str) -> List[str]:
    """The ticket's fault code plus its aliases in both directions (a Z_FIGHTING ticket may answer COPLANAR_Z_FIGHT)."""
    if not code:
        return []
    out = [code]
    for canon, aliases in CODE_ALIASES.items():
        if code == canon:
            out += [a for a in aliases if a not in out]
        elif code in aliases and canon not in out:
            out.append(canon)
    return out


# ---- GBNF literals ---------------------------------------------------------
def _q(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _jlit(text: str) -> str:
    """GBNF literal matching the JSON string encoding of `text`."""
    return _q(json.dumps(text))


def _cat(*parts: str) -> str:
    return " ".join(p for p in parts if p)


def _rn(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "x"


# ---- exact digit-range grammars -------------------------------------------
def _digit_class(a: str, b: str) -> str:
    return _q(a) if a == b else f"[{a}-{b}]"


def _last_class(allowed: Optional[str], lo: str = "0", hi: str = "9") -> str:
    chars = [c for c in (allowed or "0123456789") if lo <= c <= hi]
    if not chars:
        return ""
    return _q(chars[0]) if len(chars) == 1 else "[" + "".join(chars) + "]"


def _fixed_alts(lo: str, hi: str, allowed: Optional[str] = None) -> List[str]:
    """Alternatives matching every same-width digit string in [lo, hi] (inclusive, leading zeros allowed) whose
    LAST digit is in `allowed` (None = any digit; used for steps such as 0.005 whose grid ends in 0 or 5)."""
    width = len(lo)
    if width == 0:
        return [""]
    if width == 1:
        c = _last_class(allowed, lo, hi)
        return [c] if c else []
    a, b = lo[0], hi[0]
    if a == b:
        return [_cat(_q(a), s) for s in _fixed_alts(lo[1:], hi[1:], allowed)]
    out = [_cat(_q(a), s) for s in _fixed_alts(lo[1:], "9" * (width - 1), allowed)]
    if int(b) - int(a) > 1:
        out.append(_cat(_digit_class(str(int(a) + 1), str(int(b) - 1)), *(["[0-9]"] * (width - 2)), _last_class(allowed)))
    out.extend(_cat(_q(b), s) for s in _fixed_alts("0" * (width - 1), hi[1:], allowed))
    return out


def _int_alts(lo: int, hi: int, allowed: Optional[str] = None) -> List[str]:
    """Alternatives for every non-negative integer in [lo, hi], written without leading zeros."""
    if hi < lo:
        return []
    out: List[str] = []
    for length in range(len(str(lo)), len(str(hi)) + 1):
        lo_l = max(lo, 10 ** (length - 1) if length > 1 else 0)
        hi_l = min(hi, 10 ** length - 1)
        if lo_l <= hi_l:
            out.extend(_fixed_alts(str(lo_l).zfill(length), str(hi_l).zfill(length), allowed))
    return out


def _decimals(step: Decimal) -> int:
    exp = -step.normalize().as_tuple().exponent
    return max(0, int(exp))


def _pos_piece(a: int, b: int, d: int, allowed: Optional[str] = None) -> List[str]:
    """Scaled non-negative integers N in [a, b] rendered as I.FFF (exactly d decimals); last digit in `allowed`."""
    if b < a:
        return []
    if d == 0:
        return _int_alts(a, b, allowed)
    scale = 10 ** d
    ia, fa = divmod(a, scale)
    ib, fb = divmod(b, scale)
    dot = _q(".")
    lit = lambda n: _cat(*[_q(c) for c in str(n)])  # noqa: E731
    if ia == ib:
        return [_cat(lit(ia), dot, f) for f in _fixed_alts(str(fa).zfill(d), str(fb).zfill(d), allowed)]
    out = [_cat(lit(ia), dot, f) for f in _fixed_alts(str(fa).zfill(d), "9" * d, allowed)]
    if ib - ia > 1:
        out.extend(_cat(i, dot, *(["[0-9]"] * (d - 1)), _last_class(allowed)) for i in _int_alts(ia + 1, ib - 1))
    out.extend(_cat(lit(ib), dot, f) for f in _fixed_alts("0" * d, str(fb).zfill(d), allowed))
    return out


def numeric_range_rule(lo: float, hi: Optional[float], step: float) -> str:
    """GBNF alternation of every JSON number v on the grid k*step with lo <= v <= hi, written with exactly
    decimals(step) fraction digits (hi=None -> lo + OPEN_UPPER)."""
    st = Decimal(str(step))
    if st <= 0:
        raise ValueError("step must be > 0")
    d = _decimals(st)
    scale = Decimal(10) ** d
    lo_d = Decimal(str(lo))
    hi_d = Decimal(str(hi)) if hi is not None else lo_d + Decimal(str(OPEN_UPPER))
    if hi_d < lo_d:
        raise ValueError("empty range")
    unit = int(st * scale)  # step in units of the last decimal place (0.005 -> 5, 0.1 -> 1, 1 -> 1)
    a = int((lo_d * scale).to_integral_value(rounding=ROUND_CEILING))
    b = int((hi_d * scale).to_integral_value(rounding=ROUND_FLOOR))
    a = -(-a // unit) * unit  # snap onto the grid
    b = (b // unit) * unit
    if a > b:
        raise ValueError("empty range")
    allowed: Optional[str] = None
    if unit > 1:
        if 10 % unit != 0:
            raise ValueError(f"step {step} is not expressible as a last-digit grid")
        allowed = "".join(str(x) for x in range(0, 10, unit))
    alts: List[str] = []
    if b >= 0:
        alts.extend(_pos_piece(max(a, 0), b, d, allowed))
    if a < 0:
        alts.extend(_cat(_q("-"), s) for s in _pos_piece(max(-b, unit), -a, d, allowed))
    if not alts:
        raise ValueError("empty range")
    return " | ".join(alts)


# ---- session inputs --------------------------------------------------------
def bones_from_geo(geo_json_path: Optional[Path]) -> List[str]:
    """Distinct bone names of `minecraft:geometry[*].bones[*].name`, file order (legacy `geometry.*` blocks included)."""
    if not geo_json_path:
        return []
    try:
        doc = json.loads(Path(geo_json_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    blocks: List[Any] = []
    geos = doc.get("minecraft:geometry") if isinstance(doc, dict) else None
    if isinstance(geos, list):
        blocks.extend(geos)
    elif isinstance(doc, dict):  # pre-1.12 layout: {"geometry.x": {"bones": [...]}}
        blocks.extend(v for k, v in doc.items() if str(k).startswith("geometry.") and isinstance(v, dict))
    names: List[str] = []
    for blk in blocks:
        for bone in (blk.get("bones") or []) if isinstance(blk, dict) else []:
            n = bone.get("name") if isinstance(bone, dict) else None
            if isinstance(n, str) and n and n not in names:
                names.append(n)
    return names


def _geo_description(geo_json_path: Optional[Path]) -> Tuple[Optional[int], Optional[int], Dict[str, List[float]]]:
    """(texture_width, texture_height, bone name -> first cube size) of the first geometry block."""
    if not geo_json_path:
        return None, None, {}
    try:
        doc = json.loads(Path(geo_json_path).read_text(encoding="utf-8-sig"))
        blk = (doc.get("minecraft:geometry") or [None])[0] if isinstance(doc, dict) else None
        if blk is None and isinstance(doc, dict):
            blk = next((v for k, v in doc.items() if str(k).startswith("geometry.") and isinstance(v, dict)), None)
        if not isinstance(blk, dict):
            return None, None, {}
        desc = blk.get("description") if isinstance(blk.get("description"), dict) else blk
        tw, th = desc.get("texture_width"), desc.get("texture_height")
        sizes: Dict[str, List[float]] = {}
        for bone in blk.get("bones") or []:
            for cube in (bone.get("cubes") or []):
                if isinstance(cube.get("size"), list) and len(cube["size"]) == 3:
                    sizes.setdefault(str(bone.get("name")), [float(x) for x in cube["size"]])
                    break
        return (int(tw) if tw else None), (int(th) if th else None), sizes
    except (OSError, ValueError, TypeError, IndexError):
        return None, None, {}


def _pack_files(repo_path: Optional[Path]) -> List[str]:
    """Repo-relative posix paths of rig / entity / animation / texture files under the resolved pack roots."""
    if not repo_path or not Path(repo_path).is_dir():
        return []
    try:
        if str(BF2_SRC) not in sys.path and BF2_SRC.is_dir():
            sys.path.append(str(BF2_SRC))  # read-only import of forge-2's resolver
        from bedrock_forge_2.pack_resolver import resolve_pack_roots  # type: ignore
        roots = resolve_pack_roots(Path(repo_path))
    except Exception:
        return []
    out: List[str] = []
    repo = Path(repo_path)
    for bp, rp in roots:
        for root, patterns in ((rp, ("models/**/*.json", "entity/**/*.json", "animations/**/*.json",
                                     "render_controllers/*.json", "textures/**/*.png")),
                               (bp, ("entities/**/*.json", "animation_controllers/*.json"))):
            if not root:
                continue
            for pat in patterns:
                for f in sorted(Path(root).glob(pat)):
                    try:
                        rel = f.relative_to(repo).as_posix()
                    except ValueError:
                        continue
                    if rel not in out:
                        out.append(rel)
    return out[:MAX_FILE_ENUM]


def _bus_ips(bus_db_path: Optional[Path]) -> List[str]:
    if not bus_db_path or not Path(bus_db_path).is_file():
        return []
    try:
        conn = sqlite3.connect(f"file:{Path(bus_db_path).as_posix()}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT ip FROM world_nodes ORDER BY ip").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    return [r[0] for r in rows if isinstance(r[0], str) and re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", r[0])]


def _clamp_ranges(clamps_path: Optional[Path], ticket: Dict[str, Any]) -> Dict[str, Tuple[float, Optional[float]]]:
    """Role-scoped numeric bounds: temper_schema vehicle clamps + proposals document + the ticket's own clamps."""
    ranges: Dict[str, Tuple[float, Optional[float]]] = {}

    def take(rs: Any) -> None:
        for k, v in (rs or {}).items():
            if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                lo, hi = float(v[0]), float(v[1])
                ranges[str(k)] = (lo, None if hi >= 1.0e5 else hi)  # 1e6 sentinel = "no upper bound"

    try:
        from mule_protocol.temper_schema import vehicle_rig_clamp_proposals
        for p in vehicle_rig_clamp_proposals():
            take((p.get("compile_clamps_default") or {}).get("ranges"))
    except Exception:
        take({"min_pivot_clearance": [0.05, 1.0e6]})
    path = Path(clamps_path) if clamps_path else REPO_ROOT / "data" / "schema_tightening_proposals.json"
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
            props = doc.get("proposals") if isinstance(doc, dict) else None
            if props is None and isinstance(doc, dict) and isinstance(doc.get("active"), dict):
                props = list(doc["active"].values())
            for p in props or []:
                take((p.get("compile_clamps_default") or {}).get("ranges"))
        except (OSError, ValueError):
            pass
    take(((ticket.get("locus") or {}).get("expected_bound") or {}).get("ranges"))
    take(ticket.get("schema_clamps", {}).get("ranges") if isinstance(ticket.get("schema_clamps"), dict) else None)
    return ranges


def _key(name: str) -> str:
    return _jlit(name) + ' ":"'  # key literal incl. its colon; value rules start after `ws`


# ---- compiler --------------------------------------------------------------
def compile_session_gbnf_report(
    ticket: Dict[str, Any],
    geo_json_path: Optional[Path] = None,
    bus_db_path: Optional[Path] = None,
    clamps_path: Optional[Path] = None,
) -> Dict[str, Any]:
    ticket = ticket if isinstance(ticket, dict) else {}
    fault = ticket.get("fault") if isinstance(ticket.get("fault"), dict) else {}
    locus = ticket.get("locus") if isinstance(ticket.get("locus"), dict) else {}
    code = str(fault.get("code") or "")

    geo_path = Path(geo_json_path) if geo_json_path else None
    if geo_path is None:  # the ticket's own target file when it is a readable rig on disk
        tf = Path(str(locus.get("target_file") or "")) if locus.get("target_file") else None
        if tf and tf.is_file() and tf.name.endswith(".json"):
            geo_path = tf
    bones = bones_from_geo(geo_path)[:MAX_BONE_ENUM]
    locus_bone = locus.get("entity_or_bone")
    if not bones and isinstance(locus_bone, str) and locus_bone:
        bones = [locus_bone]  # no rig on disk: the ticket's bone is the only thing we know exists

    repo_hint = ticket.get("repo_path") or locus.get("repo_path")
    files = _pack_files(Path(str(repo_hint)) if repo_hint else None)
    tfile = str(locus.get("target_file") or "").replace("\\", "/")
    if tfile and tfile not in files and not re.match(r"^[A-Za-z]:/|^/", tfile):
        files.append(tfile)
    ips = _bus_ips(Path(bus_db_path) if bus_db_path else None)
    node_ip = str(locus.get("node_ip") or "")
    if node_ip and node_ip not in ips and not ips:
        ips = [node_ip]

    rules: Dict[str, str] = {}
    rules["ws"] = '" "?'
    rules["jstr"] = '"\\"" [a-zA-Z0-9 _.,:;()/<>=+\\-\'#%]{1,200} "\\""'
    rules["word"] = '"\\"" [a-z_]{2,48} "\\""'
    rules["bool"] = '"true" | "false"'
    rules["bone"] = " | ".join(_jlit(b) for b in bones) if bones else '"\\"" [A-Za-z0-9_.\\-]{1,48} "\\""'
    codes = _code_family(code)
    rules["code"] = " | ".join(_jlit(c) for c in codes) if codes else '"\\"" [A-Z0-9_]{2,64} "\\""'
    if files:
        rules["file"] = " | ".join(_jlit(f) for f in files)
    else:
        rules["file"] = '"\\"" [A-Za-z0-9_./\\-]{1,200} "\\""'
    if ips:
        rules["ip"] = " | ".join(_jlit(i) for i in ips)
    else:
        rules["ip"] = '"\\"" [0-9.]{7,15} "\\""'

    ranges = _clamp_ranges(clamps_path, ticket)
    numeric: Dict[str, Dict[str, Any]] = {}

    def add_num(name: str, lo: float, hi: Optional[float], step: float) -> None:
        try:
            rules["n-" + _rn(name)] = numeric_range_rule(lo, hi, step)
        except ValueError:
            return
        numeric[name] = {"min": lo, "max": hi if hi is not None else lo + OPEN_UPPER, "step": step}

    for name, (lo, hi) in sorted(ranges.items()):
        integral = float(lo).is_integer() and (hi is None or float(hi).is_integer())
        add_num(name, lo, hi, DEFAULT_STEP.get(name, 1.0 if integral else ZFIGHT_STEP))
    add_num("offset_px", ZFIGHT_STEP, ZFIGHT_MAX_OFFSET, ZFIGHT_STEP)
    add_num("delta_axis", -ZFIGHT_MAX_OFFSET, ZFIGHT_MAX_OFFSET, ZFIGHT_STEP)
    add_num("margin_px", 0, 8, 1)

    tw, th, sizes = _geo_description(geo_path)
    uv_ok = False
    if tw and th and isinstance(locus_bone, str) and locus_bone in sizes:
        sx, sy, sz = sizes[locus_bone]
        span_u, span_v = int(round(2 * (sx + sz))), int(round(sy + sz))
        if tw - span_u >= 0 and th - span_v >= 0:
            add_num("uv_u", 0, tw - span_u, 1)
            add_num("uv_v", 0, th - span_v, 1)
            uv_ok = True

    extras: List[str] = []
    for name in sorted(ranges):
        if "n-" + _rn(name) in rules:
            extras.append(f'{_jlit(name)} ":" ws n-{_rn(name)}')
    if "n-offset-px" in rules:
        extras.append(f'{_jlit("offset_px")} ":" ws n-offset-px')
    if "n-delta-axis" in rules:
        extras.append(f'{_jlit("delta")} ":" ws "[" ws n-delta-axis "," ws n-delta-axis "," ws n-delta-axis ws "]"')
    if "n-margin-px" in rules:
        extras.append(f'{_jlit("margin_px")} ":" ws n-margin-px')
    if uv_ok:
        extras.append(f'{_jlit("uv_u")} ":" ws n-uv-u')
        extras.append(f'{_jlit("uv_v")} ":" ws n-uv-v')
        extras.append(f'{_jlit("uv")} ":" ws "[" ws n-uv-u "," ws n-uv-v ws "]"')
    extras += [
        f'{_jlit("entity_or_bone")} ":" ws bone',
        f'{_jlit("parent")} ":" ws bone',
        f'{_jlit("target_file")} ":" ws file',
        f'{_jlit("node_ip")} ":" ws ip',
        f'{_jlit("mirror")} ":" ws bool',
        f'{_jlit("coupled_aabb_check")} ":" ws bool',
        f'{_jlit("strip_mirror_if_inflated")} ":" ws bool',
    ]
    rules["extra"] = " | ".join(extras)

    root = "root ::= patch | guard"
    patch = ('patch ::= "{" ws ' + _jlit("action") + ' ":" ws ' + _jlit("patch_rig") + ' "," ws ' + _jlit("op") +
             ' ":" ws word "," ws ' + _jlit("target") + ' ":" ws bone "," ws ' + _jlit("code") +
             ' ":" ws code ("," ws extra)* ws "}"')
    guard = ('guard ::= "{" ws ' + _jlit("action") + ' ":" ws ' + _jlit("apply_guard") + ' "," ws ' + _jlit("tool") +
             ' ":" ws jstr "," ws ' + _jlit("code") + ' ":" ws code "," ws ' + _jlit("rule") + ' ":" ws jstr ws "}"')
    body = "\n".join(f"{_rn(k)} ::= {v}" for k, v in rules.items())
    grammar = "\n".join([root, patch, guard, body]) + "\n"
    return {
        "grammar": grammar,
        "fault_code": code,
        "bones": bones,
        "target_files": files,
        "node_ips": ips,
        "ranges": numeric,
        "geo_json_path": str(geo_path) if geo_path else None,
    }


def compile_session_gbnf(
    ticket: Dict[str, Any],
    geo_json_path: Optional[Path] = None,
    bus_db_path: Optional[Path] = None,
    clamps_path: Optional[Path] = None,
) -> str:
    """Session-exact GBNF string for one shop ticket (see module docstring)."""
    return compile_session_gbnf_report(ticket, geo_json_path, bus_db_path, clamps_path)["grammar"]


def vision_response_gbnf(codes: Sequence[str], bones: Sequence[str] = ()) -> str:
    """GBNF for the render_rig_views reply: {"verdict": ..., "code": <closed enum>, "locus": {"entity_or_bone": ...}}.

    `codes` is the closed defect-code set (eval_adapter.VISION_ENUM_CODES). `bones` (the legend's bone names) pins the
    locus to the legend plus "none"; empty means any JSON string. Opt-in for llama.cpp's `grammar` field; the Stage 2A
    vision leg still runs unconstrained."""
    if not codes:
        raise ValueError("vision_response_gbnf needs at least one code")
    code_alt = " | ".join(_jlit(c) for c in codes)
    bone_alt = " | ".join(_jlit(b) for b in list(bones) + ["none"]) if bones else 'string'
    return "\n".join([
        'root ::= "{" ws "\\"verdict\\"" ws ":" ws verdict ws "," ws "\\"code\\"" ws ":" ws code ws "," ws '
        '"\\"locus\\"" ws ":" ws "{" ws "\\"entity_or_bone\\"" ws ":" ws bone ws "}" ws "}"',
        'verdict ::= ' + _jlit("APPROVE") + " | " + _jlit("REJECT"),
        "code ::= " + code_alt,
        "bone ::= " + bone_alt,
        'string ::= "\\"" [^"\\\\\\n]* "\\""',
        "ws ::= [ \\t\\n]*",
        "",
    ]).replace("\n", "\n")
