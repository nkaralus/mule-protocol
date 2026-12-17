"""GET /digest: plain text, six sections, ANSI stripped, <= 9500 chars; helper script present. CPU only."""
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
                content_log_dir=tmp_path / "nolog", rd_path=rd, log_dir=logs, repos={"mule-protocol": D.REPO_ROOT})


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
        assert all(s in body for s in SECTIONS) and ESC not in body and len(body) <= 9500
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
