"""Idempotent RAG 2 topology & contract indexer.

Inspects live PC paths, GGUF/safetensors models, engine-telemetry-bus rules,
bedrock-forge-2 @mcp.tool() AST signatures, and client MCP configs, then
upserts structured entries into data/system_topology_rag.sqlite.
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

MULE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MULE_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, rag2_manifest, rag2_write, sync_refinery_to_rag2_fts  # noqa: E402

HOME = Path.home()
FORGE_ROOT = HOME / "bedrock-forge-2"  # bedrock-forge-2 is the active workbench; bedrock-forge-mcp is legacy
BUS_ROOT = HOME / "engine-telemetry-bus"
SETTLEMENT_ROOT = HOME / "bedrock-settlement-runtime"
AIRSHIP_ROOT = HOME / "bedrock-airship"


def _index_pc_paths() -> None:
    repos = {
        "bedrock-forge-2": FORGE_ROOT,
        "bedrock-forge-mcp (legacy)": HOME / "bedrock-forge-mcp",
        "engine-telemetry-bus": BUS_ROOT,
        "bedrock-settlement-runtime": SETTLEMENT_ROOT,
        "bedrock-airship": AIRSHIP_ROOT,
        "mule-protocol": MULE_ROOT,
    }
    verified_repos = {k: {"path": str(v), "exists": v.exists()} for k, v in repos.items()}
    venv_bins = []
    scripts_dir = FORGE_ROOT / ".venv" / "Scripts"
    if scripts_dir.exists():
        venv_bins = [str(p) for p in sorted(scripts_dir.glob("bedrock-forge-*.exe"))]

    rag2_write({
        "id": "pc_paths:repos_and_venvs",
        "domain": "pc_paths",
        "title": "Verified Local Repositories and .venv Executables",
        "when_to_use": "Before referencing any repo path, .venv executable, or SQLite DB on this PC.",
        "do_not_use": "Do not guess drive letters or assume Linux-only paths on Windows.",
        "payload": {
            "repos": verified_repos,
            "venv_executables": venv_bins,
            "rag1_db": str(MULE_ROOT / "rag" / "workspace_rag.db"),
            "workbench_rag_db": str(FORGE_ROOT / "data" / "workbench_rag.sqlite"),
            "rag2_db": str(RAG2_DB_PATH),
            "mule_ro_mcp_proxy": str(Path(os.environ.get("TEMP", "")) / "mule_ro_mcp.py"),
            "wsl_mapping_rule": "Windows C:\\Users\\Nkara\\... maps to /mnt/c/Users/Nkara/... in WSL/Ubuntu.",
        },
    })

    com_mojang = HOME / "AppData" / "Local" / "Packages" / "Microsoft.MinecraftUWP_8wekyb3d8bbwe" / "LocalState" / "games" / "com.mojang"
    rag2_write({
        "id": "pc_paths:com_mojang",
        "domain": "pc_paths",
        "title": "Minecraft Bedrock com.mojang Development Folders",
        "when_to_use": "Deploying behavior/resource packs or reading content logs.",
        "do_not_use": "Do not write directly to release packs without PathGuard checks.",
        "payload": {
            "com_mojang_root": str(com_mojang),
            "exists": com_mojang.exists(),
            "development_behavior_packs": str(com_mojang / "development_behavior_packs"),
            "development_resource_packs": str(com_mojang / "development_resource_packs"),
        },
    })


def _index_models_and_vram() -> None:
    search_dirs = [
        SETTLEMENT_ROOT / "tools" / "models",
        FORGE_ROOT / "tools" / "models",
        HOME / "InvokeAI" / "models",
        Path("C:/InvokeAI/models"),
    ]
    found_weights = []
    for d in search_dirs:
        if d.exists():
            for ext in ("*.gguf", "*.safetensors"):
                for p in d.rglob(ext):
                    found_weights.append({"name": p.name, "path": str(p), "size_mb": round(p.stat().st_size / (1024 * 1024), 1)})

    runtime_index_path = FORGE_ROOT / "data" / "forge_model_runtime_index.json"
    runtime_profiles = {}
    if runtime_index_path.exists():
        try:
            runtime_profiles = json.loads(runtime_index_path.read_text(encoding="utf-8")).get("profiles", {})
        except Exception:
            runtime_profiles = {}

    rag2_write({
        "id": "models_and_vram:ports_and_lease",
        "domain": "models_and_vram",
        "title": "Locked Port Map, Discovered Weights, and 12 GB RTX 5070 VRAM Lease",
        "when_to_use": "Before starting llama-server, InvokeAI, or dispatching vision/LLM workers.",
        "do_not_use": "Never run :8080/:8081/:8082 simultaneously with InvokeAI :9090 on 12 GB VRAM.",
        "payload": {
            "ports": {
                "8080": "Main LLM worker (llama-server)",
                "8081": "Gemma 4 E4B/E2B vision (llama-server)",
                "8082": "Qwen 2.5 3B GBNF router (llama-server)",
                "8765": "Mule RAG + RAG 2 (rag_server.py)",
                "8766": "DevMode read-only MCP bridge (mule_ro_mcp.py)",
                "8770": "Bedrock Forge Workbench UI",
                "8771": "Cora daemon",
                "9090": "InvokeAI image generation",
            },
            "vram_lease_rule": "12 GB RTX 5070 sequential VRAM lease: stop :8080/:8081/:8082 (tools/stop_llama.ps1) before image generation on :9090 or launching Minecraft.Windows.exe.",
            "discovered_weights": found_weights[:50],
            "runtime_profiles": runtime_profiles,
        },
    })


def _live_frame_card() -> dict:
    """Task-frame example and key rules taken from the live MuleValidator, so the card cannot drift from the spec.

    Fails loudly if the example stops validating (spec changed): fix the example here, never ship a stale card.
    """
    from mule import MuleValidator

    v = MuleValidator()
    spec_slots = v.slots
    example = {
        "frame_id": "0x0001",
        "time_slot": spec_slots["time_slot"]["enum"][2],
        "subnet": "10.2.2.0/24",
        "op": "export_model",
        "target": "%PackExporter",
        "ref": "10.2.2.10",
        "exclude": ["untyped_variables", "relative_paths_up_tree"],
    }
    raw = json.dumps(example, separators=(",", ":"), ensure_ascii=True)
    ok, _, errs = v.validate_raw(raw)
    if not ok:
        raise SystemExit(f"telemetry_bus frame example no longer passes MuleValidator: {errs}")
    return {
        "frame_format": "Single-line ASCII JSON validated by MuleValidator; every key required, no extras: " + raw,
        "frame_keys": {k: (r.get("pattern") or r.get("enum") or r.get("type")) for k, r in spec_slots.items()},
        "frame_example": example,
    }


def _index_telemetry_bus() -> None:
    rag2_write({
        "id": "telemetry_bus:subnetbus_rules",
        "domain": "telemetry_bus",
        "title": "engine-telemetry-bus (subnetbus) 10.2.2.0/24 Addressing & Frame Rules",
        "when_to_use": "Constructing or validating any subnetbus task frame, node name, or GI_1..GI_3 gate.",
        "do_not_use": "Never use underscores in %NodeName or non-ASCII characters in task frames.",
        "payload": {
            "subnet": "10.2.2.0/24",
            "addressing": {
                "reserved": ".1-.9 and .255",
                "active_nodes": ".10+",
            },
            "node_naming": "CamelCase %NodeName only (no underscores): %PartSeg00, %PivotRightHandGrip, %OutBedrock, %OutGltf, %Bp..., %Ch..., %Wr...",
            **_live_frame_card(),
            "frame_id_regex": "0x[0-9a-fA-F]{4}",
            "failure_codes": {
                "GI_1": "Target/ref/subnet mismatch. Recovery: echo exact target, ref, and subnet '10.2.2.0/24' from the task frame.",
                "GI_2": "Same-subnet or ASCII relative path isolation violation. Recovery: use ASCII relative paths within the same subnet.",
                "GI_3": "Solid AABB overlap, world box (x -128..128, y -64..192) violation, or PathGuard write fence violation. Recovery: resolve AABB overlap or stay inside world box / allowed write paths.",
            },
        },
    })


def _extract_mcp_tools(server_py: Path) -> list[dict]:
    if not server_py.exists():
        return []
    tree = ast.parse(server_py.read_text(encoding="utf-8", errors="replace"))
    tools = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_tool = any(
                (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "tool")
                or (isinstance(d, ast.Attribute) and d.attr == "tool")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id in ("_tool", "forge_tool"))
                or (isinstance(d, ast.Name) and d.id in ("_tool", "forge_tool"))
                for d in node.decorator_list
            )
            if not is_tool:
                continue
            args = []
            defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(node.args.defaults)
            for arg, default in zip(node.args.args, defaults):
                ann = ast.unparse(arg.annotation) if arg.annotation else "Any"
                dval = ast.unparse(default) if default is not None else "<required>"
                args.append({"name": arg.arg, "type": ann, "default": dval})
            doc = ast.get_docstring(node) or ""
            tools.append({
                "name": node.name,
                "file": server_py.name,
                "args": args,
                "doc_summary": doc.splitlines()[0] if doc else "",
            })
    return tools


def _index_mcp_tool_contracts() -> None:
    tools = []
    for fname in ("server.py", "server_cad.py"):
        tools.extend(_extract_mcp_tools(FORGE_ROOT / "src" / "bedrock_forge_2" / fname))

    for t in tools:
        rag2_write({
            "id": f"mcp_tool_contracts:{t['name']}",
            "domain": "mcp_tool_contracts",
            "title": f"MCP Tool: {t['name']} ({t['file']})",
            "when_to_use": t["doc_summary"] or f"Calling {t['name']} on bedrock-forge-2.",
            "do_not_use": "Do not pass wrong types or omit required arguments.",
            "payload": t,
        })

    rag2_write({
        "id": "mcp_tool_contracts:_tool_guard_gates",
        "domain": "mcp_tool_contracts",
        "title": "Mandatory tool_guard.py Prerequisite Gates & Vector Rules",
        "when_to_use": "Before calling export_canonical_rig, marketplace_preflight, pre_package_gate, or geometry tools.",
        "do_not_use": "Never skip visual_gate_check(..., query_vision=True) before packaging.",
        "payload": {
            "gates": [
                "render_rig_views must run before export_canonical_rig",
                "visual_gate_check(..., query_vision=True) must pass before marketplace_preflight / pre_package_gate",
            ],
            "vector_rule": "3-vectors must be [x, y, z] numeric lists; paths must be valid ASCII relative or repo-scoped paths.",
        },
    })


def _index_client_configs() -> None:
    configs = [
        FORGE_ROOT / ".mcp.json",
        SETTLEMENT_ROOT / ".mcp.json",
        HOME / ".agy" / "mcp.json",
        HOME / ".claude" / "settings.json",
        HOME / ".gemini" / "antigravity-cli" / "mcp.json",
    ]
    summary = {}
    for cfg in configs:
        entry = {"exists": cfg.exists()}
        if cfg.exists():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                servers = data.get("mcpServers", {})
                bf = servers.get("bedrock-forge", {})
                entry["has_bedrock_forge"] = bool(bf)
                entry["command"] = bf.get("command")
                entry["ai_family"] = (bf.get("env") or {}).get("BEDROCK_FORGE_AI_FAMILY")
            except Exception as exc:
                entry["error"] = str(exc)
        summary[str(cfg)] = entry

    rag2_write({
        "id": "client_configs:mcp_and_ai_family",
        "domain": "client_configs",
        "title": "Live Client MCP Configs & BEDROCK_FORGE_AI_FAMILY",
        "when_to_use": "Diagnosing acting_family() fail-closed errors or MCP server startup.",
        "do_not_use": "Do not leave BEDROCK_FORGE_AI_FAMILY unset in .mcp.json or .agy/mcp.json.",
        "payload": summary,
    })


def _index_forge_sop() -> None:
    """Serve bedrock-forge-2/SOP.md (workflow, standards, NEGATIVE RULES) to every client via RAG 2."""
    sop = FORGE_ROOT / "SOP.md"
    if not sop.is_file():
        return
    text = sop.read_text(encoding="utf-8")
    neg = text.split("NEGATIVE RULES", 1)[-1]
    rules = [ln[2:].strip() for ln in neg.splitlines() if ln.startswith("- NEVER")]
    rag2_write({
        "id": "distilled_patterns:forge2_sop",
        "domain": "distilled_patterns",
        "title": "Forge 2 SOP: workflow, art/PBR standard, Bedrock compliance, release loop",
        "when_to_use": "Before touching any Bedrock project (Antigravity, Claude Code, any Forge 2 session).",
        "do_not_use": "Do not work from memory of past habits; SOP.md is authoritative.",
        "payload": {"status": "approved", "source": "bedrock-forge-2/SOP.md", "text": text},
    })
    rag2_write({
        "id": "distilled_patterns:forge2_sop_negative_rules",
        "domain": "distilled_patterns",
        "title": "Forge 2 SOP NEGATIVE RULES: what we never do",
        "when_to_use": "Before generating textures, content, scripts or packaging a .mcaddon.",
        "do_not_use": "Never treat these as optional style hints.",
        "payload": {"status": "approved", "source": "bedrock-forge-2/SOP.md", "rules": rules},
    })


def _index_flagship_rules() -> None:
    """Serve each flagship add-on's FORGE_RULES.json paths (patches/, dist/, canonical .mcaddon) via RAG 2."""
    cfg = FORGE_ROOT / "config" / "flagship_addons.json"
    if not cfg.is_file():
        return
    flagships = json.loads(cfg.read_text(encoding="utf-8")).get("flagships", [])
    summary = []
    for fl in flagships:
        root = Path(fl["local_path"])
        rules_file = Path(fl.get("rules_path") or root / "FORGE_RULES.json")
        if not rules_file.is_file():
            summary.append({"name": fl["name"], "rules_file": str(rules_file), "exists": False})
            continue
        rules = json.loads(rules_file.read_text(encoding="utf-8"))
        patches = root / rules.get("patches_dir", "patches")
        dist = root / rules.get("dist_dir", "dist")
        entry = {
            "name": fl["name"],
            "rules_file": str(rules_file),
            "exists": True,
            "patches_dir": str(patches),
            "dist_dir": str(dist),
            "canonical_mcaddon": str(dist / rules["canonical_mcaddon_name"]) if rules.get("canonical_mcaddon_name") else None,
            "protected_paths": rules.get("protected_paths", []),
            "forbidden_overrides": rules.get("forbidden_overrides", []),
        }
        summary.append(entry)
        rag2_write({
            "id": f"pc_paths:flagship_rules:{fl['name']}",
            "domain": "pc_paths",
            "title": f"{fl['name']} FORGE_RULES.json paths (patches, dist, canonical .mcaddon)",
            "when_to_use": "Before harvesting, patching, releasing or packaging this flagship add-on. Patches live in <addon>/patches/, builds in <addon>/dist/.",
            "do_not_use": "Never invent paths: PATH_INVENTION_TRAP rejects any patch outside <addon>/patches/. bedrock-forge-2/dist/marketplace and data/addon_patches no longer exist.",
            "payload": {"status": "approved", "source": str(rules_file), **entry},
        })
    rag2_write({
        "id": "pc_paths:flagship_rules_index",
        "domain": "pc_paths",
        "title": "Flagship add-ons: FORGE_RULES.json locations and artifact paths",
        "when_to_use": "To locate any flagship add-on's rules, patches/ and dist/ folders.",
        "do_not_use": "Do not look for patches in bedrock-forge-2/data/addon_patches or bundles in bedrock-forge-2/dist/marketplace; both were removed.",
        "payload": {"status": "approved", "source": str(cfg), "flagships": summary},
    })
    fcm_root = Path(r"C:\Users\Nkara\fluid-combat-movement")
    if fcm_root.is_dir():
        rag2_write({
            "id": "repo_catalog:fluid-combat-movement",
            "domain": "repo_catalog",
            "title": "fluid-combat-movement (Fluid Combat & Movement v1.4.0)",
            "when_to_use": "When working on player stances, double/triple jump, Titanfall wall-run/kick, dodge-dash, Scorpion chain pull, rolling combo meter, or Spec B player animations.",
            "do_not_use": "Never override BP/entities/player.json (PLAYER_ENTITY_CONFLICT) or add waist/body position translations (PLAYER_RIG_TORSO_DETACH).",
            "payload": {
                "status": "approved",
                "name": "fluid-combat-movement",
                "local_path": str(fcm_root),
                "rules_path": str(fcm_root / "FORGE_RULES.json"),
                "dist_mcaddon": str(fcm_root / "dist" / "fluid-combat-movement.mcaddon"),
                "capabilities": ["pbr"],
                "min_engine_version": [1, 21, 120],
                "script_apis": ["@minecraft/server@2.8.0", "@minecraft/server-ui@2.1.0"],
            },
        })


THIRD_PARTY_REPOS = {"ai-toolkit"}  # upstream clones kept for reference, not active work


def _git(repo: Path, *args: str) -> str:
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _readme_title(repo: Path) -> str:
    for name in ("README.md", "readme.md", "README.txt"):
        p = repo / name
        if p.is_file():
            try:
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    ln = ln.strip().lstrip("#").strip()
                    if ln:
                        return ln[:120]
            except OSError:
                pass
    return ""


def index_repo_catalog(home: Path = HOME, db_path: Path = RAG2_DB_PATH) -> dict:
    """Register every git repo directly under `home` in the repo_catalog domain.

    Missing repos are added; an existing entry is never overwritten (its curated text stays) and only gets its
    `local_path` filled when it had none. Remote URLs are deliberately not recorded. Idempotent."""
    from bridge.rag2_store import ensure_rag2_db
    conn = ensure_rag2_db(db_path)
    try:
        existing = {r[0].lower(): r for r in conn.execute(
            "SELECT id, payload_json, title, when_to_use, do_not_use FROM rag2_entries WHERE domain='repo_catalog'")}
    finally:
        conn.close()
    added, path_filled = [], []
    for repo in sorted((p for p in Path(home).iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: p.name.lower()):
        if not (repo / ".git").exists():
            continue
        eid = f"repo_catalog:{repo.name}"
        have = existing.get(eid.lower())
        if have:
            try:
                payload = json.loads(have[1] or "{}")
            except ValueError:
                payload = {}
            if not (payload.get("local_path") or payload.get("path") or payload.get("repo_path")):
                payload["local_path"] = str(repo)
                rag2_write({"id": have[0], "domain": "repo_catalog", "title": have[2], "when_to_use": have[3],
                            "do_not_use": have[4], "payload": payload}, db_path)  # curated text kept, only the path is added
                path_filled.append(repo.name)
            continue
        third_party = repo.name in THIRD_PARTY_REPOS
        title_hint = _readme_title(repo)
        rag2_write({
            "id": eid,
            "domain": "repo_catalog",
            "title": f"{repo.name}" + (f" ({title_hint})" if title_hint and title_hint.lower() != repo.name.lower() else ""),
            "when_to_use": ("Reference only: an upstream third-party clone, not active work." if third_party
                            else f"When a task names or touches the {repo.name} repository; check its FORGE_RULES.json / README first."),
            "do_not_use": "Do not copy its files into another repo unasked; read the repo's own rules before editing.",
            "payload": {
                "status": "approved",
                "name": repo.name,
                "local_path": str(repo),
                "kind": "third_party_clone" if third_party else "local_repo",
                "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
                "last_commit_date": _git(repo, "log", "-1", "--format=%cs"),
                "has_forge_rules": (repo / "FORGE_RULES.json").is_file(),
                "source": "index_repo_catalog",
            },
        }, db_path)
        added.append(repo.name)
    return {"added": added, "path_filled": path_filled}


def main() -> None:
    _index_pc_paths()
    _index_models_and_vram()
    _index_telemetry_bus()
    _index_mcp_tool_contracts()
    _index_client_configs()
    _index_forge_sop()
    _index_flagship_rules()
    print(json.dumps({"repo_catalog": index_repo_catalog()}))
    sync_refinery_to_rag2_fts()
    print(json.dumps(rag2_manifest(), indent=2))


if __name__ == "__main__":
    main()
