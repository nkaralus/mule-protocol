"""GET /digest[?q=]: plain text, the original six sections plus PENDING_AND_RECENT_RAG2 / PACKS_AND_LOGS, ANSI stripped, capped. CPU only."""
from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from bridge import digest as D
from bridge.rag2_store import ensure_rag2_db

SECTIONS = ["[REPOS]", "[GPU_AND_RAG]", "[REFINERY]", "[BRANCH_ROUTING]", "[LATEST_TELEMETRY_AND_GAUNTLET]", "[LOG_TAIL_AND_RD]"]
NEW_SECTIONS = ["[PENDING_AND_RECENT_RAG2]", "[PACKS_AND_LOGS]"]
ESC = "\x1b"


@pytest.fixture()
def env(tmp_path: Path):
    db = tmp_path / "rag2.sqlite"
    ensure_rag2_db(db).close()
    routing = tmp_path / "branch_routing.json"
    doc = {"window": 20, "since_ts": None, "updated_at": "2026-12-16T00:00:00+00:00",
           "routing": {"studio_build.mesh_mirror": {"mode": "local_locked", "pass_at_1": 0.95, "calls": 20}}}
    routing.write_text(json.dumps(doc), encoding="utf-8")
    logs = tmp_path / "forge_logs"
    logs.mkdir()
    (logs / "old.log").write_text("old\n", encoding="utf-8")
    lines = [f"{ESC}[31mred line {i}{ESC}[0m" for i in range(100)]
    newest = logs / "new.log"
    newest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    import os
    os.utime(logs / "old.log", (1, 1))
    rd = tmp_path / "latest_rd.md"
    rd.write_text("# R&D\n" + "x" * 3000 + f"{ESC}[1m", encoding="utf-8")
    return dict(db_path=db, routing_path=routing, forge2_data_path=routing, forge2_config_path=tmp_path / "none.json",
                content_log_dir=tmp_path / "nolog", rd_path=rd, log_dir=logs, repos={"mule-protocol": D.REPO_ROOT},
                mojang_roots_override=[])


def test_digest_has_six_sections_strips_ansi_and_tails_log(env) -> None:
    text = D.build_digest(**env)
    assert [text.index(s) for s in SECTIONS] == sorted(text.index(s) for s in SECTIONS)
    assert ESC not in text and "\x00" not in text and "<html" not in text.lower()
    assert "red line 99" in text and "red line 64" not in text and "red line 65" in text   # last 35 lines only
    assert "IN SYNC" in text and "sb.mesh_mirror" in text and "local_locked" in text
    assert text.count("x") <= D.RD_CHARS + 50  # latest_rd.md capped at 1200 chars
    assert len(text) <= D.DIGEST_MAX_CHARS


def test_digest_hard_cap_and_missing_inputs(env, tmp_path: Path) -> None:
    (env["log_dir"] / "new.log").write_text("\n".join("y" * 400 for _ in range(300)), encoding="utf-8")
    big = {"routing": {f"branch_{i}": {"mode": "probation", "pass_at_1": 1.0, "calls": 1} for i in range(400)}, "window": 20}
    env["routing_path"].write_text(json.dumps(big), encoding="utf-8")
    text = D.build_digest(**env)
    assert len(text) <= D.DIGEST_MAX_CHARS and ("[LOG_TAIL_AND_RD]" in text or text.endswith("[truncated]\n"))
    empty = D.build_digest(**{**env, "rd_path": tmp_path / "x.md", "log_dir": tmp_path / "made_here", "routing_path": tmp_path / "nope.json"})
    assert (tmp_path / "made_here").is_dir() and "none in" in empty and "latest_rd.md: not present" in empty  # dir is created


def test_get_digest_over_http(env, monkeypatch) -> None:
    from bridge import rag2_server as S
    monkeypatch.setattr(D, "build_digest", lambda: _orig_build(**env))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), S.Rag2Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
        conn.request("GET", "/digest")
        r = conn.getresponse()
        body = r.read().decode("utf-8")
        assert r.status == 200 and r.getheader("Content-Type") == "text/plain; charset=utf-8"
        assert all(s in body for s in SECTIONS) and ESC not in body and len(body) <= D.DIGEST_MAX_CHARS
    finally:
        srv.shutdown()
        srv.server_close()


_orig_build = D.build_digest


def test_start_forge_log_helper_script() -> None:
    p = D.REPO_ROOT / "scripts" / "start_forge_log.ps1"
    s = p.read_text(encoding="utf-8")
    assert "Start-Transcript" in s and ".forge_logs" in s and "AddDays(-$KeepDays)" in s and "function Start-ForgeLog" in s


def test_routing_rolls_up_mtc_branches_and_lists_only_exceptions(env) -> None:
    routing = {f"mcp_tool_contracts:forge2-tool-t{i}": {"mode": "rung2_escalate", "pass_at_1": 0.5, "calls": 2} for i in range(9)}
    routing["studio_build.compile_geo"] = {"mode": "frontier_escalate", "pass_at_1": 0.0769, "calls": 13}
    routing["render_rig_views"] = {"mode": "frontier_escalate", "pass_at_1": 0.3077, "calls": 13}
    env["routing_path"].write_text(json.dumps({"window": 20, "routing": routing}), encoding="utf-8")
    text = D.routing_section(env["routing_path"], env["routing_path"], env["forge2_config_path"])
    assert "mtc:* (9 branches): min=0.5 max=0.5 | rung2_escalate" in text
    assert "forge2-tool-t0" not in text and "sb.compile_geo | 0.0769" in text and "render_rig_views | 0.3077" in text
    routing["mcp_tool_contracts:forge2-tool-t9"] = {"mode": "hybrid", "pass_at_1": 0.9, "calls": 2}
    env["routing_path"].write_text(json.dumps({"window": 20, "routing": routing}), encoding="utf-8")
    text = D.routing_section(env["routing_path"], env["routing_path"], env["forge2_config_path"])
    assert "mtc:* (10 branches): min=0.5 max=0.9" in text and "mtc:forge2-tool-t9 | 0.9 | hybrid" in text and "t0" not in text


def test_telemetry_reports_latest_run_per_branch_and_model(env) -> None:
    import sqlite3
    conn = sqlite3.connect(env["db_path"])
    conn.execute("INSERT INTO gauntlet_telemetry (timestamp,tier,stage,pass_at_1,first_pass_mcaddon_yield,gbnf_forced_token_rate,latency_ms,error_code) VALUES ('2026-12-13T21:25:33','frontier','package_pack',1.0,0,0,0,'')")
    rows = [("2026-12-13T10:00:00", "render_rig_views", "antigravity", "frontier", 1.0, ""),
            ("2026-12-16T22:00:00", "render_rig_views", "local_gemma", "q1_adapter", 0.0, "WRONG_CODE"),
            ("2026-12-16T22:01:00", "render_rig_views", "local_gemma", "q1_adapter", 0.0, "WRONG_CODE"),
            ("2026-12-16T22:02:00", "render_rig_views", "local_gemma", "q1_adapter", 1.0, ""),
            ("2026-12-16T22:03:00", "mcp_tool_contracts:forge2-tool-x", "antigravity", "frontier", 1.0, ""),
            ("2026-12-16T23:00:00", "studio_build.mesh_mirror", "antigravity", "frontier_reference", 1.0, "")]
    conn.executemany("INSERT INTO branch_telemetry (timestamp,tool_branch,ai_family,model_tier,pass_at_1,error_code) VALUES (?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    text = D.telemetry_section(env["db_path"], env["content_log_dir"])
    assert "newest 2026-12-16T22:02:00" in text
    assert "render_rig_views | local_gemma | q1_adapter | 1.0/0.333(3)" in text and "WRONG_CODE" in text
    assert "render_rig_views | antigravity | frontier" in text          # the frontier run stays a separate row
    assert "forge2-tool-x" not in text                                   # mtc:* is rolled up in [BRANCH_ROUTING]
    assert "frontier_reference newest: sb.mesh_mirror" in text and "gauntlet_telemetry newest" in text and "package_pack" in text


def _seed_rag(db: Path) -> None:
    import sqlite3
    conn = sqlite3.connect(db)
    ents = [("review_staging:a", "review_staging", "pending card A", "MoE routing note", {"status": "pending_review", "kind": "harness_trap"}, "2026-12-17T01:00:00"),
            ("review_staging:b", "review_staging", "approved card B", "", {"status": "approved"}, "2026-12-17T02:00:00"),
            ("pat:moe", "distilled_patterns", "MoE expert offload", "when running a MoE gguf", {"tags": ["moe", "gguf"]}, "2026-12-17T03:00:00")]
    conn.executemany("INSERT INTO rag2_entries (id,domain,title,when_to_use,payload_json,updated_at) VALUES (?,?,?,?,?,?)",
                     [(i, d, t, w, json.dumps(p), ts) for i, d, t, w, p, ts in ents])
    conn.execute("INSERT INTO bloom_steel (id,tool_name,error_code,status,created_at) VALUES ('bloom-1','model_validate','HANDLER','pending','2026-12-17T04:00:00')")
    conn.execute("INSERT INTO bloom_steel (id,tool_name,error_code,status,created_at) VALUES ('bloom-2','x','','promoted','2026-12-17T05:00:00')")
    conn.commit()
    conn.close()


def test_pending_recent_and_search_are_read_only_and_capped(env) -> None:
    _seed_rag(env["db_path"])
    before = env["db_path"].read_bytes()
    text = D.pending_and_recent_section(env["db_path"])
    assert "pending review_staging (1):" in text and "pending card A" in text and "approved card B" not in text.split("pending Bloom")[0]
    assert "pending Bloom (1):" in text and "bloom-1" in text and "bloom-2" not in text
    assert text.index("pat:moe") < text.index("review_staging:b")  # newest indexed first: id | collection/kind | title | timestamp
    res = D.search_section(env["db_path"], "moe")
    assert "[RAG2_SEARCH q='moe'] 2 match(es)" in res and "pat:moe" in res and "moe,gguf" in res and "2026-12-17T03:00:00" in res
    assert "no matches" in D.search_section(env["db_path"], "zzz_nothing") and D.search_section(env["db_path"], "  ") == ""
    assert "no matches" in D.search_section(env["db_path"], "%")  # LIKE wildcards are escaped, not interpreted
    assert env["db_path"].read_bytes() == before  # strictly read-only
    full = D.build_digest(**env, q="MoE")
    assert all(x in full for x in SECTIONS + NEW_SECTIONS + ["[RAG2_SEARCH q='MoE']"]) and len(full) <= D.DIGEST_MAX_CHARS
    assert "[RAG2_SEARCH" not in D.build_digest(**env)


def test_pending_lists_are_capped(env) -> None:
    import sqlite3
    conn = sqlite3.connect(env["db_path"])
    conn.executemany("INSERT INTO bloom_steel (id,tool_name,status,created_at) VALUES (?,?,?,?)",
                     [(f"b{i}", "t", "pending", f"2026-12-17T00:{i:02d}:00") for i in range(30)])
    conn.commit()
    conn.close()
    text = D.pending_and_recent_section(env["db_path"])
    assert "pending Bloom (30):" in text and text.count("  b") >= D.PENDING_CAP and "... +10 more" in text


def test_repos_dirty_paths_capped_and_routing_names_differing_branches(tmp_path: Path, env) -> None:
    import subprocess
    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "init"], check=True)
    for i in range(20):
        (repo / f"f{i:02d}.txt").write_text("x")
    text = D.repos_section({"fluid-combat-movement": repo, "clean": D.REPO_ROOT / "nonexistent"})
    assert "fluid-combat-movement:" in text and "dirty=20" in text and "f14.txt" in text and "f15.txt" not in text and "... +5 more" in text
    assert "mule-quant-lab" not in D.default_repos() and (D.MOE_LAB_NAME in D.default_repos()) == (D.REPO_ROOT.parent / D.MOE_LAB_NAME).is_dir()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    r = {"studio_build.mesh_mirror": {"mode": "hybrid", "pass_at_1": 0.5, "calls": 3}, "render_rig_views": {"mode": "hybrid", "pass_at_1": 0.5, "calls": 3}}
    a.write_text(json.dumps({"routing": r}), encoding="utf-8")
    b.write_text(json.dumps({"routing": {**r, "studio_build.mesh_mirror": {"mode": "local_locked", "pass_at_1": 1.0, "calls": 3}, "extra_only_there": r["render_rig_views"]}}), encoding="utf-8")
    out = D.routing_section(a, b, tmp_path / "c.json")
    assert "DIFFERS" in out and "differing branches (2): extra_only_there, sb.mesh_mirror" in out and "render_rig_views," not in out.split("differing")[1]
    assert "differing" not in D.routing_section(a, a, tmp_path / "c.json")


def test_gpu_hint_only_when_vram_high_and_no_llama(monkeypatch, tmp_path: Path) -> None:
    calls = {"top": 0}
    def fake_run(cmd, timeout=6.0):
        return {"nvidia-smi": "5000 MiB, 12227 MiB", "tasklist": ""}[cmd[0]]
    monkeypatch.setattr(D, "_run", fake_run)
    monkeypatch.setattr(D, "gpu_top_processes", lambda n=3: calls.__setitem__("top", calls["top"] + 1) or "chrome.exe(pid 1) 900 MiB")
    db = tmp_path / "r.sqlite"
    D.ensure_rag2_db(db) if hasattr(D, "ensure_rag2_db") else __import__("bridge.rag2_store", fromlist=["x"]).ensure_rag2_db(db).close()
    assert "gpu top users" in D.gpu_and_rag_section(db) and calls["top"] == 1
    monkeypatch.setattr(D, "_run", lambda cmd, timeout=6.0: {"nvidia-smi": "500 MiB, 12227 MiB", "tasklist": ""}[cmd[0]])
    assert "gpu top users" not in D.gpu_and_rag_section(db) and calls["top"] == 1
    monkeypatch.setattr(D, "_run", lambda cmd, timeout=6.0: {"nvidia-smi": "5000 MiB, 12227 MiB", "tasklist": '"llama-server.exe","42","Console","1","9 K"'}[cmd[0]])
    assert "gpu top users" not in D.gpu_and_rag_section(db) and "42" in D.gpu_and_rag_section(db)
    def boom(n=3):
        raise RuntimeError("x")
    monkeypatch.setattr(D, "_run", fake_run)
    monkeypatch.setattr(D, "gpu_top_processes", boom)
    assert "gpu top users: unavailable" in D.gpu_and_rag_section(db)  # fails cleanly


def test_telemetry_forensics_names_run_model_gguf_and_fault_detail(env) -> None:
    import sqlite3
    conn = sqlite3.connect(env["db_path"])
    conn.execute("INSERT INTO branch_telemetry (timestamp,session_id,tool_branch,ai_family,model_tier,pass_at_1,error_code) VALUES ('2026-12-17T10:00:00','run-xyz','studio_build.mesh_mirror','local_qwen','q1_adapter',0.0,'CONTRACT')")
    conn.commit()
    conn.close()
    rep = {"session": "run-xyz", "text_model": "qwen-forge-v2-Q4_K_M.gguf", "vision_model": "v.gguf",
           "per_branch": {"mesh_mirror": {"misses": [{"fault": "CONTRACT: x", "fault_detail": "CONTRACT: missing key 'axis'\nsecond line"}]}}}
    (env["db_path"].parent / "gauntlet_stage2b_report.json").write_text(json.dumps(rep), encoding="utf-8")
    text = D.telemetry_section(env["db_path"], env["content_log_dir"])
    assert f"store: {env['db_path']}" in text
    assert "sb.mesh_mirror | run_id=run-xyz | model=local_qwen/qwen-forge-v2-Q4_K_M.gguf | CONTRACT: CONTRACT: missing key 'axis' second line" in text
    (env["db_path"].parent / "gauntlet_stage2b_report.json").unlink()
    assert "no fault_detail recorded" in D.telemetry_section(env["db_path"], env["content_log_dir"])


def test_packs_flags_only_version_mismatched_uuids_and_counts_log_per_pack(tmp_path: Path) -> None:
    def pack(root: Path, kind: str, folder: str, uuid: str, ver, name: str) -> None:
        d = root / "com.mojang" / kind / folder
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"header": {"name": name, "uuid": uuid, "version": ver}}), encoding="utf-8")
    r1, r2 = tmp_path / "Users" / "111111" / "games", tmp_path / "Users" / "222222" / "games"
    pack(r1, "development_behavior_packs", "forge_sentinel_bp", "aaaaaaaa-0000-0000-0000-000000000001", [0, 2, 3], "forge_sentinel BP")
    pack(r2, "development_behavior_packs", "forge_sentinel_bp", "aaaaaaaa-0000-0000-0000-000000000001", [0, 2, 2], "forge_sentinel BP")
    pack(r1, "development_behavior_packs", "same", "bbbbbbbb-0000-0000-0000-000000000002", [1, 0, 0], "Same")
    pack(r2, "development_behavior_packs", "same", "bbbbbbbb-0000-0000-0000-000000000002", [1, 0, 0], "Same")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "ContentLog2026-12-17_1.txt").write_text("\n".join([
        "12:00:00[Scripting][warning]-FORGE_TEL {\"v\":1}",
        "12:00:01[Blocks][error]-block_definitions | %APPDATA%/x/behavior_packs/MasterBlock | blocks/a.json | bad",
        "12:00:02[Actor][error]-RealismCraft 2.7 | actor_definitions | p | e",
        "12:00:03[Actor][warning]-RealismCraft 2.7 | actor_definitions | p | w",
        "12:00:04[Scripting][error]-[Bedrock Airship] boom"]), encoding="utf-8")
    text = D.packs_and_logs_section(logs, [r1 / "com.mojang", r2 / "com.mojang"])
    assert "forge_sentinel BP version: Users/111111=0.2.3, Users/222222=0.2.2" in text
    assert "version-mismatched duplicate UUIDs (1):" in text and "aaaaaaaa-0000" in text and "0.2.2" in text and "bbbbbbbb" not in text
    assert "errors=3 warnings=1" in text and "MasterBlock: 1/0" in text and "RealismCraft 2.7: 1/1" in text and "Bedrock Airship: 1/0" in text
    assert "FORGE_TEL" not in text


def test_log_tail_per_repo_non_banner_lines_and_research_digest(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    banner = ["**********************", "Windows PowerShell transcript start", "Start time: 2026"]
    (logs / "a.log").write_text("\n".join(banner + [f"fluid-combat-movement step {i}" for i in range(15)]), encoding="utf-8")
    (logs / "b.log").write_text("\n".join(banner + ["other"]), encoding="utf-8")
    res = tmp_path / "research"
    res.mkdir()
    (res / "morning_research_digest.md").write_text("# Research\nfindings here", encoding="utf-8")
    text = D.log_tail_section(tmp_path / "missing_rd.md", logs, 5, repo_names=["fluid-combat-movement", "ghost-repo"], research_dirs=[res])
    assert "repo log fluid-combat-movement <- a.log (mtime " in text and "last 10 non-banner lines):" in text
    assert "step 14" in text and "step 5" in text and "step 4" not in text.split("forge log")[0] and "Windows PowerShell transcript" not in text.split("forge log")[0]
    assert "repo log ghost-repo: no log mentions it" in text
    assert "research digest morning_research_digest.md" in text and "findings here" in text and "latest_rd.md: not present" not in text
    none = D.log_tail_section(tmp_path / "missing_rd.md", logs, 5, research_dirs=[tmp_path / "empty"])
    assert "latest_rd.md: not present (no research *.md in:" in none


def test_moe_lab_docs_are_surfaced_read_only_in_log_tail(tmp_path: Path) -> None:
    lab = tmp_path / D.MOE_LAB_NAME
    (lab / "calibration").mkdir(parents=True)
    (lab / "research").mkdir()
    (lab / "README.md").write_text("# MoE lab\n" + "readme " * 300, encoding="utf-8")
    (lab / "calibration" / "build_corpus.md").write_text("# imatrix recipe\n35% code", encoding="utf-8")
    (lab / "research" / "models_matrix.json").write_text("{}", encoding="utf-8")   # not *.md: ignored
    logs = tmp_path / "logs"
    logs.mkdir()
    before = {p: p.read_bytes() for p in lab.rglob("*") if p.is_file()}
    text = D.log_tail_section(tmp_path / "none.md", logs, 5, lab_root=lab)
    assert f"MoE lab {D.MOE_LAB_NAME}:" in text and "README.md (first 700 chars): # MoE lab readme" in text
    assert "calibration/build_corpus.md (first 700 chars): # imatrix recipe 35% code" in text and "research/*.md: not present" in text
    assert text.count("readme") <= 700 // 7 + 2                                      # capped
    (lab / "research" / "old.md").write_text("old", encoding="utf-8")
    import os
    os.utime(lab / "research" / "old.md", (1, 1))
    (lab / "research" / "new_findings.md").write_text("fresh findings", encoding="utf-8")
    text = D.log_tail_section(tmp_path / "none.md", logs, 5, lab_root=lab)
    assert "research/*.md -> new_findings.md" in text and "fresh findings" in text and "old" not in text.split("fresh findings")[1][:20]
    assert D.lab_docs_lines(tmp_path / "absent") == [] and D.lab_docs_lines(None) == []
    assert {p: p.read_bytes() for p in lab.rglob("*") if p.is_file() and p.name not in ("new_findings.md", "old.md")} == before


def test_gpu_top_processes_is_cached_for_a_few_seconds(monkeypatch) -> None:
    n = {"calls": 0}
    monkeypatch.setattr(D, "_gpu_top_processes", lambda k=3: n.__setitem__("calls", n["calls"] + 1) or f"top#{n['calls']}")
    monkeypatch.setitem(D._GPU_CACHE, "text", "")
    assert D.gpu_top_processes() == "top#1" and D.gpu_top_processes() == "top#1" and n["calls"] == 1
    monkeypatch.setitem(D._GPU_CACHE, "at", D._GPU_CACHE["at"] - D.GPU_CACHE_S - 1)  # expire
    assert D.gpu_top_processes() == "top#2"


def test_digest_forensics_reads_persisted_model_gguf_and_fault_detail_with_legacy_fallback(env) -> None:
    import sqlite3
    conn = sqlite3.connect(env["db_path"])
    conn.execute("INSERT INTO branch_telemetry (timestamp,session_id,tool_branch,ai_family,model_tier,pass_at_1,error_code,model_name,gguf,fault_detail) "
                 "VALUES ('2026-12-17T11:00:00','run-new','studio_build.mesh_mirror','local_qwen','q1_adapter',0.0,'CONTRACT','qwen-forge-v1-Q4_K_M','qwen-forge-v1-Q4_K_M.gguf','CONTRACT: bad axis')")
    conn.execute("INSERT INTO branch_telemetry (timestamp,session_id,tool_branch,ai_family,model_tier,pass_at_1,error_code) "
                 "VALUES ('2026-12-17T10:00:00','run-old','studio_build.compile_geo','local_qwen','q1_adapter',0.0,'SCHEMA')")
    conn.commit()
    conn.close()
    text = D.telemetry_section(env["db_path"], env["content_log_dir"])
    assert "sb.mesh_mirror | run_id=run-new | model=local_qwen/qwen-forge-v1-Q4_K_M [qwen-forge-v1-Q4_K_M.gguf] | CONTRACT: CONTRACT: bad axis" in text
    assert "sb.compile_geo | run_id=run-old | model=local_qwen/q1_adapter | SCHEMA: no fault_detail recorded" in text   # legacy row falls back cleanly


def test_repo_log_matching_newest_first_skips_typo_banner_only_and_matches_paths(tmp_path: Path) -> None:
    import os
    banner = ["**********************", "Windows PowerShell transcript start", "Start time: 2026", "Username: x"]
    logs = tmp_path / "logs"
    logs.mkdir()

    def mk(name: str, body: list, mtime: int) -> None:
        p = logs / name
        p.write_text("\n".join(banner + body), encoding="utf-8")
        os.utime(p, (mtime, mtime))
    mk("old.log", ["PS C:\\Users\\x\\mule-protocol> git status", "old session output"], 1000)
    mk("new.log", ["PS C:\\Users\\x\\mule-protocol> git log", "NEW session output", "Forge log: C:\\Users\\x\\.forge_logs\\new.log"], 2000)
    mk("typo.log", ["PS C:\\Users\\x\\bedrock-settlement-runtime> claide",
                    "claide : The term 'claide' is not recognized as the name of a cmdlet, function, script file,",
                    "At line:1 char:1", "+ claide", "    + CategoryInfo          : ObjectNotFound: (claide:String) [], CommandNotFoundException",
                    "PS C:\\Users\\x\\bedrock-settlement-runtime> claude"], 3000)
    mk("banner_only.log", [], 4000)
    mk("settle_real.log", ["PS C:\\Users\\x\\bedrock-settlement-runtime> pytest", "12 passed"], 500)
    mk("forge2.log", ["cwd = C:\\Users\\x\\bedrock-forge-2", "forge-2 work"], 600)
    mk("lookalike.log", ["see mule-protocol-old for details"], 5000)   # not the repo folder: must not match
    text = "\n".join(D._repo_log_tails(logs, ["mule-protocol", "bedrock-settlement-runtime", "bedrock-forge-2", "ghost"]))
    assert "repo log mule-protocol <- new.log" in text and "NEW session output" in text and "old session output" not in text
    assert "repo log bedrock-settlement-runtime <- settle_real.log" in text and "claide" not in text      # typo transcript skipped despite newer mtime
    assert "repo log bedrock-forge-2 <- forge2.log" in text and "forge-2 work" in text
    assert "repo log ghost: no log mentions it" in text and "banner_only" not in text and "lookalike" not in text


def test_digest_forensics_lists_production_failures_before_external_lab_rows(env) -> None:
    import sqlite3
    conn = sqlite3.connect(env["db_path"])
    sql = ("INSERT INTO branch_telemetry (timestamp,session_id,tool_branch,ai_family,model_tier,pass_at_1,error_code,model_name) VALUES (?,?,?,?,?,0.0,'CONTRACT',?)")
    for i in range(8):  # newer legacy lab failures would fill the whole 6-row budget if mixed in
        conn.execute(sql, (f"2026-12-17T20:{i:02d}:00", f"lab-{i}", f"studio_build.lab_branch_{i}", "local_qwen", "external_lab", "LFM2-lab"))
    conn.execute(sql, ("2026-12-17T10:00:00", "prod-run", "studio_build.mesh_mirror", "local_qwen", "q1_adapter", "qwen-forge-v1"))
    conn.commit()
    conn.close()
    text = D.telemetry_section(env["db_path"], env["content_log_dir"])
    prod = text.index("run_id=prod-run")
    note = text.index("external_lab (never routed): 8 (branch, run) groups")
    assert prod < note and text.count("run_id=lab-") == 2 and "run_id=lab-7" in text   # newest 2 lab rows only


def test_telemetry_table_lists_production_rows_above_newer_external_lab_rows(env) -> None:
    import sqlite3
    conn = sqlite3.connect(env["db_path"])
    sql = "INSERT INTO branch_telemetry (timestamp,session_id,tool_branch,ai_family,model_tier,pass_at_1,error_code) VALUES (?,?,?,?,?,0.0,'CONTRACT')"
    conn.execute(sql, ("2026-12-17T20:00:00", "lab-run", "studio_build.lab_branch", "external_lab", "external_lab"))
    conn.execute(sql, ("2026-12-17T10:00:00", "prod-run", "studio_build.prod_branch", "local_qwen", "q1_adapter"))
    conn.commit()
    conn.close()
    text = D.telemetry_section(env["db_path"], env["content_log_dir"])
    assert text.index("sb.prod_branch | local_qwen") < text.index("sb.lab_branch | external_lab")
