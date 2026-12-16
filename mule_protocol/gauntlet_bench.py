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
from mule_protocol.branch_report import record_branch_event  # noqa: E402

BF2_ROOT = REPO_ROOT.parent / "bedrock-forge-2"
SCHEMA_DIR = BF2_ROOT / "schemas" / "studio_ops"
BRANCHES = ("compile_geo", "mesh_mirror", "mesh_extrude_taper", "mesh_bevel_chamfer", "mesh_auto_uv",
            "anim_keyframe_track", "anim_procedural_cycle", "anim_controller_graph", "paint_pbr")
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
    if op == "mesh_mirror":
        bones = [f"{_BONES[(i + k) % len(_BONES)]}_left" for k in range(n(1, 3))]
        about = f(-4, 4)
        return (f"On model '{name}', mirror the bones {bones} from the left side to the right across the X plane at x={about}.",
                {"model": name, "bones": bones, "side": "left", "about": about})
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
    lines = [f"- {k}{' (required)' if k in req else ''}: {brief(v)}{SHAPE_HINTS.get(k, '')}" for k, v in props.items()]
    return f"Contract for op \"{op}\":\n" + "\n".join(lines)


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
    try:
        return {"json_schema": to_json_schema(spec), "gbnf": to_gbnf(spec), "keys": list(task["expected"]), "free_slots": free}
    except Exception as exc:  # a slot the GBNF subset cannot express: schema-only
        return {"json_schema": to_json_schema(spec), "gbnf": "", "keys": list(task["expected"]), "free_slots": free,
                "gbnf_error": str(exc)[:120]}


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
        return False, "CONTRACT:" + e.message[:80]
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
                for b in BRANCHES:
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
    frontier_roots: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    """`generate(system, user) -> (text, token_pieces, latency_ms)`. Returns the per-branch scorecard."""
    from mule_protocol.eval_adapter import grammar_forced_tokens

    session = "gauntlet-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    tasks = build_tasks(branches, per_branch)
    per: Dict[str, Dict[str, Any]] = {}
    for t in tasks:
        gram = task_grammar(t)
        user = f"{contract_prompt(t['op'])}\n\nRequest: {t['request']}\nAnswer with the one-line JSON step only."
        text, pieces, lat = generate(SYSTEM, user)
        ok, fault = score_task(t, text)
        forced, total = grammar_forced_tokens(pieces, gram["keys"]) if pieces else (0, 0)
        retries, total_lat = 0, lat
        first_ok = ok
        while not ok and retries < MAX_RETRIES:  # NAK retry with the validator message
            retries += 1
            text, pieces2, lat2 = generate(SYSTEM, user + f"\n\nYour previous answer was rejected ({fault}). Fix it and answer again.")
            total_lat += lat2
            ok, fault = score_task(t, text)
        rate = round(forced / total, 4) if total else 0.0
        b = per.setdefault(t["op"], {"tasks": 0, "pass_first": 0, "pass_after_retry": 0, "retries": 0, "forced": 0, "tokens": 0,
                                     "latency_ms": 0.0, "faults": {}})
        b["tasks"] += 1
        b["pass_first"] += int(first_ok)
        b["pass_after_retry"] += int(ok)
        b["retries"] += retries
        b["forced"] += forced
        b["tokens"] += total
        b["latency_ms"] += total_lat
        if not first_ok:
            code = fault.split(":")[0]
            b["faults"][code] = b["faults"].get(code, 0) + 1
        if log:
            record_branch_event(tool_branch=f"studio_build.{t['op']}", ai_family="local_qwen", model_tier=LOCAL_TIER, rung=1,
                                pass_at_1=1.0 if first_ok else 0.0, retry_count=retries, latency_ms=total_lat,
                                error_code="" if first_ok else fault.split(":")[0], gbnf_forced_token_rate=rate,
                                session_id=session, db_path=db_path, forced_rate_source="hf_estimate")
    card: Dict[str, Any] = {}
    for op, b in per.items():
        n = b["tasks"]
        card[op] = {"samples": n, "pass_at_1": round(b["pass_first"] / n, 4), "pass_after_retry": round(b["pass_after_retry"] / n, 4),
                    "gbnf_forced_token_rate": round(b["forced"] / b["tokens"], 4) if b["tokens"] else 0.0,
                    "avg_latency_ms": round(b["latency_ms"] / n, 1), "retry_count": b["retries"], "top_faults": b["faults"]}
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


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Branch gauntlet: 12 tasks per studio_build sub-branch on the local q1 adapter.")
    ap.add_argument("--adapter", default="data/qwen-forge-v1")
    ap.add_argument("--db", default="")
    ap.add_argument("--branches", default=",".join(BRANCHES))
    ap.add_argument("--per-branch", type=int, default=TASKS_PER_BRANCH)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--live", action="store_true", help="accepted for symmetry with the runbook: the run is always against the real adapter")
    ap.add_argument("--dump-tasks", action="store_true", help="print the tasks and exit (no model)")
    ap.add_argument("--out", default="data/gauntlet_report.json")
    args = ap.parse_args(argv)
    branches = tuple(b for b in args.branches.split(",") if b)
    if args.dump_tasks:
        print(json.dumps(build_tasks(branches, args.per_branch), indent=1))
        return 0
    adir = Path(args.adapter)
    if not adir.is_dir():
        print(json.dumps({"ok": False, "error": f"adapter not found: {adir}"}))
        return 3
    gen = _HFGenerator(str(adir), args.max_new_tokens)
    try:
        res = run_gauntlet(gen, branches=branches, per_branch=args.per_branch,
                           db_path=Path(args.db) if args.db else RAG2_DB_PATH, model_tag=adir.name)
    finally:
        gen.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
