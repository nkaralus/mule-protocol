"""Multi-model branch gauntlet (python -m mule_protocol.gauntlet_bench).

Benchmarks the local q1 adapter (Qwen 2.5 Coder, data/qwen-forge-v1) on the bedrock-forge-2 `studio_build` sub-branches
compile_geo, mesh_mirror, mesh_extrude_taper, mesh_bevel_chamfer, mesh_auto_uv, anim_keyframe_track,
anim_procedural_cycle, anim_controller_graph and paint_pbr: 12 deterministic tasks each (108 in all).

A task is a plain-English step request with exact parameters; the model must answer with one one-line JSON object
`{"op": ..., <args>}`. A generation passes (Pass@1 = first attempt) when it
  1. parses as exactly one JSON object with the right `op`,
  2. validates against the op's contract schema (bedrock-forge-2/schemas/studio_ops/<op>.schema.json, read only), and
  3. carries every expected argument value.
Constrained decoding: the grammar for each task is compiled with mule.constrain.to_gbnf / to_json_schema (scalar
slots; object-valued slots are free). Decoding itself is greedy, and the grammar is applied as a conformance check:
`gbnf_forced_token_rate` is the share of generated tokens a grammar-constrained sampler would have masked (same
estimator as eval_adapter.grammar_forced_tokens). A task that fails is retried up to MAX_RETRIES times with the
validator message appended (NAK); `retry_count` is the number of retries used.

Every task is logged to RAG 2 `branch_telemetry` (tool_branch `studio_build.<op>`, model_tier `q1_adapter`). Frontier
reference baselines (`claude_code` / `antigravity`) are NOT generated: they are read from the real bedrock-forge-2
`.forge_bus.sqlite` branch_telemetry rows (read only, PASS share per op) and logged as model_tier `frontier_reference`,
which branch_policy excludes from the local lock decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH  # noqa: E402
from mule_protocol.branch_report import EXTERNAL_LAB_TIER, is_production_model, record_branch_event  # noqa: E402

BF2_ROOT = REPO_ROOT.parent / "bedrock-forge-2"
SCHEMA_DIR = BF2_ROOT / "schemas" / "studio_ops"
BRANCHES = ("compile_geo", "mesh_mirror", "mesh_extrude_taper", "mesh_bevel_chamfer", "mesh_auto_uv",
            "anim_keyframe_track", "anim_procedural_cycle", "anim_controller_graph", "paint_pbr")
EXTRA_BRANCHES = ("compile_geo_archetype", "compile_geo_part")  # Stage 2A text ops, not part of the default 9-branch run
TEXT_OPS = BRANCHES + EXTRA_BRANCHES
VISION_BRANCH = "render_rig_views"  # scored on the Gemma inspector (+ mmproj), not a studio_build op
STAGE_2A_BRANCHES = ("compile_geo_archetype", "compile_geo_part", "mesh_mirror", VISION_BRANCH)
TASKS_PER_BRANCH = 12
MAX_RETRIES = 2
LOCAL_TIER = "q1_adapter"
FRONTIER_TIER = "frontier_reference"
SYSTEM = ("You emit exactly one studio_build step for bedrock-forge-2 as a single-line JSON object: "
          '{"op": "<op>", ...arguments}. Use only the argument names of the contract. No prose, no markdown, no <think>.')

SHAPE_HINTS = {  # shapes the contract leaves as a bare "object"
    "states": ' shape {"<state>": {"animations": ["<anim>"], "transitions": [{"<target state>": "<molang>"}]}}',
    "tracks": ' shape {"<bone>": {"rotation": {"<seconds>": [x, y, z]}}}',
    "materials": ' shape {"<bone>": "<material>"}',
}
_NAMES = ("wyvern", "golem", "drake", "sentinel", "mantis", "gargoyle", "hound", "skiff", "turret", "walker", "scarab", "kraken")
_BONES = ("arm", "leg", "wing", "tail", "horn", "fin", "claw", "tentacle", "antenna", "blade", "mast", "boom")


# ---------------------------------------------------------------- tasks
def _task(op: str, i: int) -> Tuple[str, Dict[str, Any]]:
    """(plain-English request, expected arguments) for task i of `op`. Pure function of (op, i)."""
    r = random.Random(int(hashlib.sha256(f"{op}:{i}".encode()).hexdigest()[:12], 16))
    name = _NAMES[i % len(_NAMES)]
    bone = _BONES[(i * 5 + 3) % len(_BONES)]
    n = lambda lo, hi: r.randint(lo, hi)  # noqa: E731
    f = lambda lo, hi: round(r.uniform(lo, hi), 1)  # noqa: E731
    if op == "compile_geo":
        mc = n(50, 900)
        return (f"Compile the rig '{name}' into a .geo.json named '{name}_geo' for an entity, with at most {mc} cubes.",
                {"rig": name, "out": f"{name}_geo", "kind": "entity", "max_cubes": mc})
    if op == "compile_geo_archetype":
        arch = ("biped", "quadruped", "hull")[i % 3]  # every archetype is covered, scale and kind are seeded
        scale = r.choice([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
        kind = r.choice(["entity", "block"])
        return (f"Assemble a {arch} rig named '{name}' at scale {scale} as a {kind} model.",
                {"name": name, "archetype": arch, "scale": scale, "kind": kind})
    if op == "compile_geo_part":
        parent = _BONES[(i * 5 + 7) % len(_BONES)]  # always a different bone than `bone` (offset 4 of 12)
        origin = [f(-8, 8), f(0, 24), f(-8, 8)]
        size = [n(1, 8), n(1, 8), n(1, 8)]
        return (f"In model '{name}', add bone '{bone}' under parent '{parent}' with origin {origin} and size {size}.",
                {"bone": bone, "model": name, "parent": parent, "origin": origin, "size": size})
    if op == "mesh_mirror":
        bones = [f"{_BONES[(i + k) % len(_BONES)]}_left" for k in range(n(1, 3))]
        about = f(-4, 4)
        # bedrock-forge-2 mesh_mirror accepts exactly one of `bones` (explicit list) or `side` (every bone on that side); giving
        # both is an H_PARAM refusal, so the task expects `bones` only (it used to demand both: unsatisfiable, 12/12 WRONG_VALUE).
        return (f"On model '{name}', mirror exactly these bones across the X plane at x={about}: {bones}. Name the bones explicitly.",
                {"model": name, "bones": bones, "about": about})
    if op == "mesh_extrude_taper":
        ln, ss, seg = f(4, 30), n(3, 8), n(2, 6)
        axis = r.choice(["+x", "-x", "+y", "-y", "+z", "-z"])
        return (f"On model '{name}', extrude a tapering chain named '{bone}' of length {ln} along {axis}, starting thickness {ss}, in {seg} segments.",
                {"model": name, "bone": bone, "length": ln, "start_size": ss, "axis": axis, "segments": seg})
    if op == "mesh_bevel_chamfer":
        w, h, d = n(4, 20), n(4, 20), n(4, 20)
        cs, st = f(0.5, 2.0), n(1, 3)
        return (f"On model '{name}', create a bevelled box bone '{bone}' of width {w}, height {h}, depth {d} with chamfer size {cs} in {st} steps on all edges.",
                {"model": name, "bone": bone, "width": w, "height": h, "depth": d, "chamfer_size": cs, "chamfer_steps": st, "edges": "all"})
    if op == "mesh_auto_uv":
        tw, th = r.choice([32, 64, 128, 256]), r.choice([32, 64, 128, 256])
        mode = r.choice(["repack", "fill"])
        return (f"Auto-unwrap model '{name}' onto a {tw}x{th} texture using the {mode} mode.",
                {"model": name, "texture_width": tw, "texture_height": th, "mode": mode})
    if op == "anim_keyframe_track":
        dur = f(0.5, 4.0)
        deg = n(10, 60)
        anim = f"{name}_wave"
        tracks = {bone: {"rotation": {"0.0": [0, 0, 0], str(dur): [deg, 0, 0]}}}
        return (f"For entity '{name}', add the animation '{anim}' lasting {dur} seconds that rotates bone '{bone}' from [0,0,0] at 0.0 to [{deg},0,0] at {dur}.",
                {"entity": name, "animation": anim, "duration": dur, "tracks": tracks})
    if op == "anim_procedural_cycle":
        intent = r.choice(["continuous_spin", "oscillate", "hover_bob"])
        dur = f(0.5, 4.0)
        axis = r.choice(["x", "y", "z"])
        exp: Dict[str, Any] = {"entity": name, "intent": intent, "bone": bone, "axis": axis, "duration": dur}
        return (f"For entity '{name}', add a {intent} procedural cycle on bone '{bone}', axis {axis}, duration {dur} seconds.", exp)
    if op == "anim_controller_graph":
        a, b = r.choice([("idle", "walk"), ("idle", "fly"), ("rest", "attack"), ("idle", "swim")])
        states = {a: {"animations": [f"{a}_loop"], "transitions": [{b: f"query.is_{b} > 0.5"}]},
                  b: {"animations": [f"{b}_loop"], "transitions": [{a: f"query.is_{b} < 0.5"}]}}
        return (f"For entity '{name}', build an animation controller with states '{a}' and '{b}', starting in '{a}'; '{a}' plays '{a}_loop' and moves to '{b}' when query.is_{b} > 0.5, '{b}' plays '{b}_loop' and returns when query.is_{b} < 0.5.",
                {"entity": name, "states": states, "initial_state": a})
    if op == "paint_pbr":
        seed = n(1, 99999)
        mats = {bone: r.choice(["iron", "brass", "copper", "wood", "stone", "cloth"])}
        return (f"Paint rig '{name}' with the procedural PBR painter, seed {seed}, material {mats[bone]} on bone '{bone}'.",
                {"rig": name, "seed": seed, "materials": mats})
    raise KeyError(op)


def build_tasks(branches: Tuple[str, ...] = BRANCHES, per_branch: int = TASKS_PER_BRANCH) -> List[Dict[str, Any]]:
    out = []
    for op in branches:
        for i in range(per_branch):
            text, expected = _task(op, i)
            out.append({"id": f"{op}-{i:02d}", "op": op, "request": text, "expected": {"op": op, **expected}})
    return out


# ---------------------------------------------------------------- contract / grammar
def load_contract(op: str) -> Dict[str, Any]:
    doc = json.loads((SCHEMA_DIR / f"{op}.schema.json").read_text(encoding="utf-8"))
    return doc.get("inputs") or {}


def contract_prompt(op: str) -> str:
    c = load_contract(op)
    props = c.get("properties") or {}

    def brief(v: Dict[str, Any]) -> str:
        if "enum" in v:
            return "one of " + "|".join(str(x) for x in v["enum"])
        t = v.get("type")
        lim = ""
        if "minimum" in v or "maximum" in v:
            lim = f" [{v.get('minimum', '')}..{v.get('maximum', '')}]"
        return f"{t}{lim}" if t else "any"
    req = set(c.get("required") or [])
    group = EXCLUSIVE_GROUPS.get(op, ())
    lines = [f"- {k}{' (required)' if k in req else ''}{' (oneOf)' if k in group else ''}: {brief(v)}{SHAPE_HINTS.get(k, '')}"
             for k, v in props.items()]
    if group:
        lines.append("- oneOf: exactly one of " + " | ".join(f"`{k}`" for k in group) + " must be present, never both")
    note = CONTRACT_NOTES.get(op)
    return f"Contract for op \"{op}\":\n" + "\n".join(lines) + (f"\nNote: {note}" if note else "")


def task_grammar(task: Dict[str, Any]) -> Dict[str, Any]:
    """to_json_schema / to_gbnf of the task skeleton: `op` plus the expected keys (scalar slots; objects stay free)."""
    from mule.constrain import to_gbnf, to_json_schema

    props = load_contract(task["op"]).get("properties") or {}
    slots: Dict[str, Any] = {"op": {"type": "string", "enum": [task["op"]]}}
    free: List[str] = []
    for k in task["expected"]:
        if k == "op":
            continue
        p = props.get(k, {})
        t = p.get("type")
        if t in ("string", "integer", "number", "boolean"):
            rule = {x: p[x] for x in ("type", "enum", "minimum", "maximum") if x in p}
            if t == "string" and "pattern" in p:
                rule["pattern"] = p["pattern"].lstrip("^").rstrip("$")
            if t == "string" and "enum" not in rule and "pattern" not in rule:
                rule["pattern"] = "[a-z][a-z0-9_]{0,31}"
            slots[k] = rule
        elif t == "array" and (p.get("items") or {}).get("type") in ("string", "number", "integer"):
            it = p["items"]
            irule = {x: it[x] for x in ("type", "enum", "minimum", "maximum") if x in it}
            if it.get("type") == "string":
                irule["pattern"] = "[a-z][a-z0-9_]{0,31}"
            slots[k] = {"type": "array", "items": irule, "minItems": 1, "maxItems": 64}
        else:
            free.append(k)
    spec = {"title": f"studio_build:{task['op']}", "slots": slots}
    schema = _with_exclusive_groups(task["op"], to_json_schema(spec), props)
    try:
        return {"json_schema": schema, "gbnf": to_gbnf(spec), "keys": list(task["expected"]), "free_slots": free}
    except Exception as exc:  # a slot the GBNF subset cannot express: schema-only
        return {"json_schema": schema, "gbnf": "", "keys": list(task["expected"]), "free_slots": free,
                "gbnf_error": str(exc)[:120]}


def _with_exclusive_groups(op: str, schema: Dict[str, Any], props: Dict[str, Any]) -> Dict[str, Any]:
    """Express an engine XOR as `oneOf` ({required:[a]} | {required:[b]}): both-present and neither-present fail it.

    The group members stop being unconditionally required and every member is declared, so the schema allows either
    spelling but never both. The GBNF stays the single-key skeleton of the expected answer (a grammar that is sampled
    can therefore never emit both).
    """
    group = EXCLUSIVE_GROUPS.get(op)
    if not group:
        return schema
    out = {**schema, "properties": dict(schema["properties"])}
    for k in group:
        if k not in out["properties"] and isinstance(props.get(k), dict):
            out["properties"][k] = {x: v for x, v in props[k].items() if x != "description"}
    out["required"] = [k for k in schema["required"] if k not in group]
    out["oneOf"] = [{"required": [k]} for k in group if k in out["properties"]]
    return out


# ---------------------------------------------------------------- scoring
def _first_object(text: str) -> Optional[Dict[str, Any]]:
    from mule_protocol.eval_adapter import extract_json_object

    return extract_json_object(text)


def _equal(got: Any, want: Any) -> bool:
    if isinstance(want, float) or isinstance(got, float):
        try:
            return abs(float(got) - float(want)) < 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(want, dict):
        return isinstance(got, dict) and set(got) == set(want) and all(_equal(got[k], want[k]) for k in want)
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(_equal(a, b) for a, b in zip(got, want))
    return got == want


# Argument aliases the forge-2 engine treats as the same input (studio._compile_geo_archetype reads name|rig, archetype|template).
ARG_ALIASES: Dict[str, Dict[str, str]] = {"compile_geo_archetype": {"rig": "name", "template": "archetype"}}
# Prompt notes for contract rules a bare property list hides (appended by contract_prompt).
# Argument groups the engine accepts exactly one member of (JSON-schema `oneOf`): giving two is an H_PARAM refusal.
EXCLUSIVE_GROUPS: Dict[str, Tuple[str, ...]] = {"mesh_mirror": ("bones", "side")}
CONTRACT_NOTES: Dict[str, str] = {
    "compile_geo": "Only `rig` is required. `rig` and `out` must match ^[a-z][a-z0-9_]{0,31}$ (lowercase snake_case, 1-32 chars, no dots, "
                   "spaces or file extensions); `identifier`, if given, must match ^geometry[.][a-z0-9_.]{1,64}$. No other keys are allowed "
                   "(additionalProperties: false); `joint_tolerance` (number 0..8, default 0.5) is the only optional tuning key besides "
                   "`kind` and `max_cubes`.",
    "compile_geo_archetype": "Give `name` (not rig) and `archetype` (not template); `name`, `archetype`, `scale` and `kind` are the only keys needed.",
    "mesh_mirror": "Give exactly one of `bones` (explicit list) or `side`, never both; `model` is always required. "
                   "When the request names the bones, emit `bones` and leave `side` out entirely.",
}


def _engine_rules(op: str, args: Dict[str, Any]) -> str:
    """Engine refusals the JSON schema cannot express ('' when satisfied)."""
    if op == "mesh_mirror" and (("bones" in args) == ("side" in args)):
        return "mesh_mirror needs exactly one of bones | side"
    return ""


def fold_aliases(op: str, obj: Dict[str, Any]) -> Dict[str, Any]:
    """Rename engine-equivalent argument aliases onto the canonical key when the canonical key is absent."""
    out = dict(obj)
    for alias, canon in ARG_ALIASES.get(op, {}).items():
        if alias in out and canon not in out:
            out[canon] = out.pop(alias)
    return out


def score_task(task: Dict[str, Any], text: str) -> Tuple[bool, str]:
    """(passed, fault_code). fault_code is '' on a pass: NO_JSON | BAD_OP | CONTRACT | WRONG_VALUE | EXTRA_TEXT."""
    import jsonschema

    obj = _first_object(text)
    if obj is None:
        return False, "NO_JSON"
    if obj.get("op") != task["op"]:
        return False, "BAD_OP"
    args = {k: v for k, v in obj.items() if k != "op"}
    try:
        jsonschema.Draft202012Validator(load_contract(task["op"])).validate(args)
    except jsonschema.ValidationError as e:
        where = e.json_path if getattr(e, "json_path", "$") not in ("", "$") else ""
        return False, "CONTRACT:" + e.message[:160] + (f" @ {where}" if where else "")
    rule = _engine_rules(task["op"], args)
    if rule:
        return False, "CONTRACT:" + rule
    obj = fold_aliases(task["op"], obj)
    for k, want in task["expected"].items():
        if not _equal(obj.get(k), want):
            return False, f"WRONG_VALUE:{k}"
    body = text.strip()
    if not body.startswith("{") or "```" in body or "<think>" in body.lower():
        return False, "EXTRA_TEXT"
    return True, ""


# ---------------------------------------------------------------- frontier references
def frontier_baselines(search_roots: Optional[List[Path]] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{ai_family: {branch: {samples, pass_rate, avg_latency_ms}}} from real forge-2 branch_telemetry rows (read only).

    Counts rows whose op ends with the branch name (studio_mesh_mirror -> mesh_mirror) for ai_family in
    claude_code / antigravity. A family or branch with no rows is simply absent: no baseline is invented."""
    roots = search_roots if search_roots is not None else [BF2_ROOT / "showcase_output", Path.home() / "forge2_projects", BF2_ROOT / "data"]
    acc: Dict[Tuple[str, str], List[Tuple[int, float]]] = {}
    for root in roots:
        for db in (root.glob("**/.forge_bus.sqlite") if root.is_dir() else []):
            try:
                con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
                rows = con.execute("SELECT ai_family, op, outcome, latency_ms FROM branch_telemetry").fetchall()
                con.close()
            except sqlite3.Error:
                continue
            for fam, op, outcome, lat in rows:
                if fam not in ("claude_code", "antigravity") or not op:
                    continue
                for b in TEXT_OPS:
                    if str(op).endswith(b):
                        acc.setdefault((str(fam), b), []).append((1 if outcome == "PASS" else 0, float(lat or 0.0)))
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for (fam, b), vals in acc.items():
        out.setdefault(fam, {})[b] = {"samples": len(vals), "pass_rate": round(sum(v[0] for v in vals) / len(vals), 4),
                                      "avg_latency_ms": round(sum(v[1] for v in vals) / len(vals), 1)}
    return out


# ---------------------------------------------------------------- run
def run_gauntlet(
    generate: Callable[[str, str], Tuple[str, List[str], float]],
    *,
    branches: Tuple[str, ...] = BRANCHES,
    per_branch: int = TASKS_PER_BRANCH,
    db_path: Path = RAG2_DB_PATH,
    log: bool = True,
    model_tag: str = "qwen-forge-v1",
    gguf: str = "",
    frontier_roots: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    """`generate(system, user) -> (text, token_pieces, latency_ms)`. Returns the per-branch scorecard."""
    from mule_protocol.eval_adapter import grammar_forced_tokens

    session = "gauntlet-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    # a model that is not the production adapter is recorded under its real name but in a tier the policy compiler ignores
    local_tier = LOCAL_TIER if is_production_model(model_tag, "text") else EXTERNAL_LAB_TIER
    local_family = "local_qwen" if local_tier == LOCAL_TIER else EXTERNAL_LAB_TIER
    tasks = build_tasks(branches, per_branch)
    per: Dict[str, Dict[str, Any]] = {}
    for t in tasks:
        gram = task_grammar(t)
        user = f"{contract_prompt(t['op'])}\n\nRequest: {t['request']}\nAnswer with the one-line JSON step only."
        text, pieces, lat = generate(SYSTEM, user)
        first_text = text
        ok, fault = score_task(t, text)
        probe = getattr(generate, "measure_forced", None)  # real grammar sampler (llama.cpp) when the backend has one
        if probe is not None:
            forced, total, src = probe(SYSTEM, user, gram, text, pieces)
        else:
            forced, total = grammar_forced_tokens(pieces, gram["keys"]) if pieces else (0, 0)
            src = "hf_estimate"
        sampler = getattr(generate, "sample_vram", None)
        used_mb = sampler() if sampler is not None else None
        retries, total_lat = 0, lat
        first_ok, first_fault = ok, fault  # the first attempt's fault: a retry that passes must not blank it
        while not ok and retries < MAX_RETRIES:  # NAK retry with the validator message
            retries += 1
            text, pieces2, lat2 = generate(SYSTEM, user + f"\n\nYour previous answer was rejected ({fault}). Fix it and answer again.")
            total_lat += lat2
            ok, fault = score_task(t, text)
        rate = round(forced / total, 4) if total else 0.0
        b = per.setdefault(t["op"], {"tasks": 0, "pass_first": 0, "pass_after_retry": 0, "retries": 0, "forced": 0, "tokens": 0,
                                     "latency_ms": 0.0, "faults": {}, "vram_used_max": None, "forced_src": set()})
        b["forced_src"].add(src)
        if used_mb is not None:
            b["vram_used_max"] = used_mb if b["vram_used_max"] is None else max(b["vram_used_max"], used_mb)
        b["tasks"] += 1
        b["pass_first"] += int(first_ok)
        b["pass_after_retry"] += int(ok)
        b["retries"] += retries
        b["forced"] += forced
        b["tokens"] += total
        b["latency_ms"] += total_lat
        if not first_ok:
            code = first_fault.split(":")[0]
            b["faults"][code] = b["faults"].get(code, 0) + 1
            miss = {"id": t["id"], "fault": first_fault, "recovered": bool(ok), "first_text": first_text[:240],
                    # exact first-attempt failure for diagnosis; `fault` / error_code keep their short code semantics
                    "fault_detail": first_fault, "payload": _first_object(first_text)}
            if not ok:
                miss["final_fault"], miss["final_text"] = fault, text[:600]
            b.setdefault("misses", []).append(miss)
        if log:
            record_branch_event(tool_branch=f"studio_build.{t['op']}", ai_family=local_family, model_tier=local_tier, rung=1,
                                pass_at_1=1.0 if first_ok else 0.0, retry_count=retries, latency_ms=total_lat,
                                error_code="" if first_ok else first_fault.split(":")[0], gbnf_forced_token_rate=rate,
                                session_id=session, db_path=db_path, forced_rate_source=src, model_name=model_tag, gguf=gguf,
                                fault_detail="" if first_ok else first_fault)
    card: Dict[str, Any] = {}
    baseline = getattr(generate, "vram_baseline_mb", None)
    for op, b in per.items():
        n = b["tasks"]
        card[op] = {"samples": n, "pass_at_1": round(b["pass_first"] / n, 4), "pass_after_retry": round(b["pass_after_retry"] / n, 4),
                    "gbnf_forced_token_rate": round(b["forced"] / b["tokens"], 4) if b["tokens"] else 0.0,
                    "forced_rate_source": "+".join(sorted(b["forced_src"])),
                    "avg_latency_ms": round(b["latency_ms"] / n, 1), "retry_count": b["retries"], "top_faults": b["faults"],
                    "misses": b.get("misses", []),
                    "vram_delta_mb": (b["vram_used_max"] - baseline) if (b["vram_used_max"] is not None and baseline is not None) else None}
    refs = frontier_baselines(frontier_roots)
    if log:
        for fam, per_b in refs.items():
            for br, v in per_b.items():
                record_branch_event(tool_branch=f"studio_build.{br}", ai_family=fam, model_tier=FRONTIER_TIER, rung=0,
                                    pass_at_1=v["pass_rate"], latency_ms=v["avg_latency_ms"], session_id=session + f"-ref-{v['samples']}",
                                    db_path=db_path)
    return {"ok": True, "session": session, "model_tag": model_tag, "tasks": len(tasks), "per_branch": card,
            "frontier_reference": refs,
            "decoding": "greedy; grammar (mule.constrain.to_gbnf / to_json_schema) applied as conformance check + forced-token estimate"}


class _HFGenerator:
    def __init__(self, adapter: str, max_new_tokens: int = 320):
        from mule_protocol.eval_adapter import TextAdapterRunner

        self.r = TextAdapterRunner(adapter, "", max_new_tokens=max_new_tokens)

    def __call__(self, system: str, user: str) -> Tuple[str, List[str], float]:
        prompt = self.r.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                                tokenize=False, add_generation_prompt=True)
        t0 = time.perf_counter()
        text = self.r._generate(prompt)
        return text, list(self.r._pieces), (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        self.r.close()


# ---------------------------------------------------------------- llama.cpp backend (Stage 2A)
DEFAULT_TEXT_GGUF = "models/gguf/qwen-forge-v1/qwen-forge-v1-Q4_K_M.gguf"  # the live promoted adapter (active_models.json), not -prev
DEFAULT_VISION_GGUF = "models/gguf/gemma4-inspector-v1/gemma4-inspector-v1-Q8_0.gguf"
DEFAULT_MMPROJ = "models/gguf/gemma4-inspector-v1/mmproj-gemma4-inspector-v1-f16.gguf"
DEFAULT_VRAM_TOLERANCE_MB = 64  # desktop apps move the used-VRAM figure by a few MB; a loaded model is GBs


def gpu_used_mb() -> Optional[int]:
    """Total used VRAM from nvidia-smi (per-process figures are N/A under WDDM). None when it cannot be read."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout.split()
        return int(out[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _llama_server_pids() -> List[int]:
    import subprocess

    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(p[1]) for p in (ln.replace('"', "").split(",") for ln in out.splitlines()) if len(p) > 1 and p[1].isdigit()]


def _port_busy(port: int) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _verify_teardown(proc: Any, baseline: Optional[int], tol_mb: int, wait_s: float = 60.0) -> Dict[str, Any]:
    """The server this run started must be gone and the GPU back to its pre-start level (within tol_mb)."""
    deadline = time.time() + wait_s
    used: Optional[int] = None
    while True:
        exited = proc is None or proc.poll() is not None
        used = gpu_used_mb()
        if exited and used is not None and baseline is not None and used <= baseline + tol_mb:
            break
        if time.time() > deadline:
            break
        time.sleep(1.0)
    delta = (used - baseline) if (used is not None and baseline is not None) else None
    return {"pid_exited": bool(exited), "vram_after_teardown_mb": used, "vram_delta_after_teardown_mb": delta,
            "ok": bool(exited and delta is not None and delta <= tol_mb)}


def heavy_leg(name: str, gguf: str, port: int, *, mmproj: str = "", ctx: int = 4096, tol_mb: int = DEFAULT_VRAM_TOLERANCE_MB,
              baseline_wait_s: float = 5.0):
    """One heavy llama-server at a time: refuses to start next to another llama-server or on a busy port, records the
    pre-start VRAM, and after the server is terminated asserts the process exited and VRAM is back within tol_mb of the
    pre-start figure (RuntimeError otherwise, so the next leg never starts on a leaked model). Yields (base_url, leg)."""
    from contextlib import contextmanager
    from mule_protocol.verify_gguf import llama_server

    @contextmanager
    def _cm():
        others = _llama_server_pids()
        if others:
            raise RuntimeError(f"[{name}] another llama-server is running (PID {others}); one heavy model at a time. "
                               "This run only terminates servers it started: stop that one first.")
        if _port_busy(port):
            raise RuntimeError(f"[{name}] port {port} is already in use")
        for p in (gguf, mmproj):
            if p and not Path(p).is_file():
                raise FileNotFoundError(f"[{name}] missing model file: {p}")
        time.sleep(baseline_wait_s)  # let a just-terminated previous leg settle before sampling the baseline
        baseline = gpu_used_mb()
        if baseline is None:
            raise RuntimeError(f"[{name}] nvidia-smi unavailable: cannot assert the VRAM delta")
        holder: Dict[str, Any] = {}
        leg: Dict[str, Any] = {"leg": name, "port": port, "gguf": str(gguf), "mmproj": str(mmproj) or None, "vram_baseline_mb": baseline}
        try:
            with llama_server(str(gguf), mmproj=str(mmproj), port=port, ctx=ctx, on_proc=lambda p: holder.setdefault("proc", p)) as base:
                leg["pid"] = holder["proc"].pid
                time.sleep(2.0)
                leg["vram_loaded_mb"] = gpu_used_mb()
                yield base, leg
        finally:
            leg.update(_verify_teardown(holder.get("proc"), baseline, tol_mb))
            if not leg["ok"] and sys.exc_info()[0] is None:
                raise RuntimeError(f"[{name}] teardown failed: {json.dumps(leg)}")
    return _cm()


def _pieces_from(resp: Dict[str, Any]) -> List[str]:
    """Token strings of a llama.cpp /completion answer (field name differs across builds); [] when absent."""
    probs = resp.get("completion_probabilities") or resp.get("probs") or []
    out = []
    for p in probs:
        piece = p.get("content") if isinstance(p, dict) else None
        if piece is None and isinstance(p, dict):
            piece = p.get("token")
        if piece is not None:
            out.append(str(piece))
    return out


def _diff_runs(a: List[str], b: List[str]) -> int:
    """Interventions between an unconstrained and a grammar-constrained completion: maximal runs of differing tokens."""
    import difflib

    return sum(1 for tag, *_ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal")


def _compact(text: str) -> List[str]:
    """Characters of `text` with every whitespace outside a JSON string removed. The task grammars emit compact JSON
    (`{"a":1,"b":[2]}`), so spacing alone is never a sampler decision and must not count as an intervention."""
    out: List[str] = []
    in_str = esc = False
    for ch in text.strip():
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif not ch.isspace():
            out.append(ch)
    return out


class _LlamaGenerator:
    """Qwen GGUF on llama-server (greedy). Pass@1 is scored on the UNCONSTRAINED completion (same semantics as the HF run);
    the forced-token rate comes from a second completion under the task's real GBNF grammar: each maximal run of
    characters where the constrained output differs from the unconstrained one (whitespace outside strings ignored) is
    one sampler intervention, over the unconstrained token count. Tasks whose grammar cannot be compiled, or that have
    free object slots, fall back to the HF estimator and are labelled hf_estimate so branch_policy never cages on them."""

    def __init__(self, base: str, *, max_new_tokens: int = 320, vram_baseline_mb: Optional[int] = None):
        self.base = base
        self.max_new_tokens = max_new_tokens
        self.vram_baseline_mb = vram_baseline_mb
        self._last_prompt = ""

    @staticmethod
    def _prompt(system: str, user: str) -> str:
        return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"

    def _complete(self, prompt: str, grammar: str = "") -> Tuple[str, List[str], float]:
        from mule_protocol.eval_adapter import pseudo_tokens
        from mule_protocol.verify_gguf import _post

        body: Dict[str, Any] = {"prompt": prompt, "n_predict": self.max_new_tokens, "temperature": 0, "top_k": 1,
                                "n_probs": 1, "cache_prompt": False}
        if grammar:
            body["grammar"] = grammar
        t0 = time.perf_counter()
        resp = _post(self.base + "/completion", body)
        lat = (time.perf_counter() - t0) * 1000.0
        text = str(resp.get("content") or "")
        return text, (_pieces_from(resp) or pseudo_tokens(text)), lat

    def __call__(self, system: str, user: str) -> Tuple[str, List[str], float]:
        self._last_prompt = self._prompt(system, user)
        return self._complete(self._last_prompt)

    def measure_forced(self, system: str, user: str, gram: Dict[str, Any], text: str, pieces: List[str]) -> Tuple[int, int, str]:
        from mule_protocol.eval_adapter import grammar_forced_tokens

        if not gram.get("gbnf") or gram.get("free_slots") or not pieces:
            forced, total = grammar_forced_tokens(pieces, gram["keys"]) if pieces else (0, 0)
            return forced, total, "hf_estimate"
        ctext, _cpieces, _lat = self._complete(self._prompt(system, user), gram["gbnf"])
        return min(_diff_runs(_compact(text), _compact(ctext)), len(pieces)), len(pieces), "llama_cpp_gbnf"

    def sample_vram(self) -> Optional[int]:
        return gpu_used_mb()


def select_vision_rows(n: int, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """n rows spread evenly over the held-out tail 15% of the vision set (the split eval_adapter / verify_gguf use) whose
    SoM image exists on disk. Deterministic. NOTE: the tail is a positional split, not a model-held-out one."""
    p = path or (REPO_ROOT / "data" / "pure_steel_vision_sft.jsonl")
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    hold = rows[-max(1, int(round(len(rows) * 0.15))):]
    hold = [r for r in hold if Path(str(r.get("image") or "")).is_file()]
    if len(hold) <= n:
        return hold
    return [hold[int(i * len(hold) / n)] for i in range(n)]


def run_vision_leg(predict: Callable[[Dict[str, Any]], Dict[str, Any]], rows: List[Dict[str, Any]], *, db_path: Path = RAG2_DB_PATH,
                   log: bool = True, session: str = "", vram_sampler: Optional[Callable[[], Optional[int]]] = None,
                   vram_baseline_mb: Optional[int] = None, model_name: str = "", gguf: str = "") -> Dict[str, Any]:
    """render_rig_views: the Gemma inspector reads a Set-of-Mark sheet / zoom and must name the defect code.
    Pass = the predicted code equals the reference code. No grammar is applied to this branch (free JSON from a vision
    prompt), so the forced-token rate is reported as 0.0 with source `not_applicable` and never feeds the cage gate."""
    from mule_protocol.eval_adapter import normalize_bone, normalize_defect_code, vision_code_in_enum

    ok_n = parse_n = bone_n = 0
    misses: List[Dict[str, Any]] = []  # per-sample expected vs predicted trace for every miss (nothing else records it)
    lat_total = 0.0
    faults: Dict[str, int] = {}
    used_max: Optional[int] = None
    for row in rows:
        try:
            expected = json.loads(row["messages"][-1]["content"])
        except Exception:
            expected = {"code": row.get("error_code"), "locus": None}
        t0 = time.perf_counter()
        pred = predict(row)
        lat = (time.perf_counter() - t0) * 1000.0
        lat_total += lat
        if vram_sampler is not None:
            u = vram_sampler()
            if u is not None:
                used_max = u if used_max is None else max(used_max, u)
        pred = pred if isinstance(pred, dict) else {}
        parsed = bool(pred)
        parse_n += int(parsed)
        passed = parsed and normalize_defect_code(pred.get("code")) == normalize_defect_code(expected.get("code"))
        ok_n += int(passed)
        exp_b = normalize_bone((expected.get("locus") or {}).get("entity_or_bone")) if isinstance(expected.get("locus"), dict) else None
        got_b = normalize_bone((pred.get("locus") or {}).get("entity_or_bone")) if isinstance(pred.get("locus"), dict) else None
        bone_n += int(got_b == exp_b)
        if not passed:
            code = "NO_JSON" if not parsed else ("WRONG_CODE" if vision_code_in_enum(pred.get("code")) else "OUT_OF_ENUM")
            faults[code] = faults.get(code, 0) + 1
            misses.append({"id": row.get("id"), "view": row.get("view"), "fault": code,
                           "expected_code": normalize_defect_code(expected.get("code")) or "CLEAN",
                           "predicted_code": normalize_defect_code(pred.get("code")) or "CLEAN" if parsed else None})
        if log:
            record_branch_event(tool_branch=VISION_BRANCH, ai_family="local_gemma" if is_production_model(model_name, "vision") else EXTERNAL_LAB_TIER,
                                model_tier=LOCAL_TIER if is_production_model(model_name, "vision") else EXTERNAL_LAB_TIER, rung=1,
                                pass_at_1=1.0 if passed else 0.0, retry_count=0, latency_ms=lat,
                                error_code="" if passed else ("NO_JSON" if not parsed else ("WRONG_CODE" if vision_code_in_enum(pred.get("code")) else "OUT_OF_ENUM")),
                                gbnf_forced_token_rate=0.0, session_id=session, db_path=db_path, forced_rate_source="not_applicable",
                                model_name=model_name, gguf=gguf, fault_detail="" if passed else f"{pred.get('code')!r} expected {expected.get('code')!r}")
    n = len(rows)
    return {"samples": n, "pass_at_1": round(ok_n / n, 4) if n else 0.0, "pass_after_retry": round(ok_n / n, 4) if n else 0.0,
            "json_parse_rate": round(parse_n / n, 4) if n else 0.0, "entity_or_bone_accuracy": round(bone_n / n, 4) if n else 0.0,
            "gbnf_forced_token_rate": 0.0, "forced_rate_source": "not_applicable",
            "avg_latency_ms": round(lat_total / n, 1) if n else 0.0, "retry_count": 0, "top_faults": faults, "misses": misses,
            "vram_delta_mb": (used_max - vram_baseline_mb) if (used_max is not None and vram_baseline_mb is not None) else None}


def run_llama_stage(branches: Tuple[str, ...], per_branch: int, *, db_path: Path = RAG2_DB_PATH, text_gguf: str = DEFAULT_TEXT_GGUF,
                    vision_gguf: str = DEFAULT_VISION_GGUF, mmproj: str = DEFAULT_MMPROJ, text_port: int = 8080, vision_port: int = 8081,
                    tol_mb: int = DEFAULT_VRAM_TOLERANCE_MB, max_new_tokens: int = 320, log: bool = True,
                    vision_grammar: bool = True) -> Dict[str, Any]:
    """Text branches on the :8080 Qwen GGUF first; that server is terminated and VRAM asserted back to its pre-start level
    BEFORE the :8081 Gemma + mmproj leg starts (render_rig_views); that leg is torn down and asserted the same way."""
    from mule_protocol.verify_gguf import _DEFAULT_GRAMMAR, _vision_gguf_predict

    text_b = tuple(b for b in branches if b in TEXT_OPS)
    want_vision = VISION_BRANCH in branches
    unknown = [b for b in branches if b not in TEXT_OPS and b != VISION_BRANCH]
    if unknown:
        raise ValueError(f"unknown branches: {unknown}")
    session = "gauntlet-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    legs: List[Dict[str, Any]] = []
    card: Dict[str, Any] = {}
    refs: Dict[str, Any] = {}
    if text_b:
        with heavy_leg("text:8080", text_gguf, text_port) as (base, leg):
            gen = _LlamaGenerator(base, max_new_tokens=max_new_tokens, vram_baseline_mb=leg["vram_baseline_mb"])
            res = run_gauntlet(gen, branches=text_b, per_branch=per_branch, db_path=db_path, log=log,
                               model_tag=Path(text_gguf).stem, gguf=Path(text_gguf).name)
            card.update(res["per_branch"])
            refs = res["frontier_reference"]
            leg["branches"] = list(text_b)
        legs.append(leg)  # leg dict is completed (teardown assertion) when the with-block exits
    if want_vision:
        rows = select_vision_rows(per_branch)
        with heavy_leg("vision:8081", vision_gguf, vision_port, mmproj=mmproj, ctx=8192) as (base, leg):
            # closed code enum (on by default; makes OUT_OF_ENUM impossible, so switch it off with --no-vision-grammar when diagnosing)
            card[VISION_BRANCH] = run_vision_leg(_vision_gguf_predict(base, grammar=None if not vision_grammar else _DEFAULT_GRAMMAR), rows, db_path=db_path, log=log, session=session,
                                                 vram_sampler=gpu_used_mb, vram_baseline_mb=leg["vram_baseline_mb"],
                                                 model_name=Path(vision_gguf).stem, gguf=Path(vision_gguf).name)
            leg["branches"] = [VISION_BRANCH]
        legs.append(leg)
    return {"ok": all(l.get("ok") for l in legs), "session": session, "backend": "llama.cpp", "stage": "2A",
            "text_model": Path(text_gguf).name if text_b else None, "vision_model": Path(vision_gguf).name if want_vision else None,
            "tasks": sum(v["samples"] for v in card.values()), "per_branch": card, "legs": legs, "frontier_reference": refs,
            "decoding": "greedy; Pass@1 on the unconstrained completion; forced-token rate = grammar interventions of a "
                        "real llama.cpp GBNF run (text branches); render_rig_views has no grammar (not_applicable)"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Branch gauntlet: 12 tasks per studio_build sub-branch on the local q1 adapter.")
    ap.add_argument("--adapter", default="data/qwen-forge-v1")
    ap.add_argument("--db", default="")
    ap.add_argument("--no-telemetry", action="store_true",
                    help="score only: write nothing to branch_telemetry (use for external labs / other models; "
                         "non-qwen-forge models are tagged model_tier=external_lab and ignored by compile_branch_policy anyway)")
    ap.add_argument("--branches", default=",".join(BRANCHES))
    ap.add_argument("--per-branch", "--samples", dest="per_branch", type=int, default=TASKS_PER_BRANCH,
                    help="samples per branch (--samples is an alias)")
    ap.add_argument("--backend", choices=["hf", "llama"], default="hf",
                    help="hf = in-process Unsloth adapter (default); llama = Stage 2A llama.cpp legs (:8080 text, then :8081 vision)")
    ap.add_argument("--text-gguf", default=DEFAULT_TEXT_GGUF)
    ap.add_argument("--vision-gguf", default=DEFAULT_VISION_GGUF)
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--text-port", type=int, default=8080)
    ap.add_argument("--vision-port", type=int, default=8081)
    ap.add_argument("--vram-tolerance-mb", type=int, default=DEFAULT_VRAM_TOLERANCE_MB,
                    help="max VRAM above the pre-start level allowed after a server is terminated")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--vision-grammar", action=argparse.BooleanOptionalAction, default=True,
                    help="constrain render_rig_views to the closed defect-code enum (default on; --no-vision-grammar leaves it free so OUT_OF_ENUM is logged)")
    ap.add_argument("--live", action="store_true", help="accepted for symmetry with the runbook: the run is always against the real adapter")
    ap.add_argument("--dump-tasks", action="store_true", help="print the tasks and exit (no model)")
    ap.add_argument("--out", default="data/gauntlet_report.json")
    args = ap.parse_args(argv)
    branches = tuple(b for b in args.branches.split(",") if b)
    if args.dump_tasks:
        print(json.dumps(build_tasks(tuple(b for b in branches if b in TEXT_OPS), args.per_branch), indent=1))
        return 0
    if args.backend == "llama":
        try:
            res = run_llama_stage(branches, args.per_branch, db_path=Path(args.db) if args.db else RAG2_DB_PATH,
                                  text_gguf=args.text_gguf, vision_gguf=args.vision_gguf, mmproj=args.mmproj,
                                  text_port=args.text_port, vision_port=args.vision_port, tol_mb=args.vram_tolerance_mb,
                                  max_new_tokens=args.max_new_tokens, vision_grammar=args.vision_grammar,
                                  log=not args.no_telemetry)
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 4
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 5
    unknown = [b for b in branches if b not in TEXT_OPS]
    if unknown:
        print(json.dumps({"ok": False, "error": f"unknown or llama-only branches for the hf backend: {unknown}"}))
        return 2
    adir = Path(args.adapter)
    if not adir.is_dir():
        print(json.dumps({"ok": False, "error": f"adapter not found: {adir}"}))
        return 3
    gen = _HFGenerator(str(adir), args.max_new_tokens)
    try:
        res = run_gauntlet(gen, branches=branches, per_branch=args.per_branch,
                           db_path=Path(args.db) if args.db else RAG2_DB_PATH, model_tag=adir.name, log=not args.no_telemetry)
    finally:
        gen.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
