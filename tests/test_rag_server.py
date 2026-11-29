"""bridge/rag_server.py: /api/logs (activity + errors + DLQ tail), origin checks, bad bodies, activity trimming. Runs a real server on a free port."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from bridge import rag_server as RS


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(RS, "DB_PATH", tmp_path / "rag.db")
    monkeypatch.setattr(RS, "ACTIVITY_LOG_PATH", tmp_path / "data" / "mule_activity.jsonl")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), RS.RagHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, method="GET", body=None, origin=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    if origin:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, dict(r.headers), json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"null")


def test_logs_report_activity_errors_and_dlq(server, tmp_path, monkeypatch):
    dlq = tmp_path / "dlq.jsonl"
    dlq.write_text(json.dumps({"ts": "t", "kind": "worker_naks", "file": "C:/x/y/live.py", "lines": "4:5", "instruction": "z" * 500}) + "\n", encoding="utf-8")
    monkeypatch.setenv("MULE_DLQ", str(dlq))
    assert call(server + "/api/write", "POST", {"tag": "t", "body": "hello"})[2]["saved"] is True
    assert call(server + "/api/write", "POST", raw=b"{not json")[0] == 400
    code, _, logs = call(server + "/api/logs?limit=10")
    assert code == 200
    assert [a["event"] for a in logs["activity"]] == ["write_note", "error"]
    assert len(logs["errors"]) == 1 and "bad request body" in logs["errors"][0]["details"]["error"]
    assert logs["recent_notes"][0]["body"] == "hello"
    assert logs["dlq"] == [{"ts": "t", "kind": "worker_naks", "file": "live.py", "lines": "4:5", "instruction": "z" * 120}]


def test_web_pages_cannot_read_or_write_but_the_extension_and_workbench_can(server):
    code, _, _ = call(server + "/api/write", "POST", {"tag": "x", "body": "evil"}, origin="https://evil.example")
    assert code == 403
    code, _, _ = call(server + "/api/logs", origin="https://evil.example")
    assert code == 403
    code, headers, _ = call(server + "/api/logs", origin="chrome-extension://abcdefghijklmnop")
    assert code == 200 and headers.get("Access-Control-Allow-Origin") == "chrome-extension://abcdefghijklmnop"
    code, headers, _ = call(server + "/api/search?q=x", origin="http://127.0.0.1:8770")
    assert code == 200 and headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:8770"
    code, headers, _ = call(server + "/api/logs")                       # no Origin: curl / httpx / the forge
    assert code == 200 and "Access-Control-Allow-Origin" not in headers
    req = urllib.request.Request(server + "/api/write", method="OPTIONS", headers={"Origin": "chrome-extension://abc", "Access-Control-Request-Method": "POST"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 204 and "POST" in r.headers["Access-Control-Allow-Methods"]


def test_bad_delete_is_a_400_and_logged_not_a_crash(server):
    code, _, body = call(server + "/api/delete", "POST", {"id": None})
    assert code == 400 and body["ok"] is False
    assert call(server + "/api/logs")[2]["errors"][-1]["details"]["path"] == "/api/delete"


def note_count(tmp_path):
    import sqlite3
    conn = sqlite3.connect(tmp_path / "rag.db")
    n = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    conn.close()
    return n


def test_cora_mind_is_separate_from_notes(server, tmp_path):
    for ch, body in (("thought", "Plan: views, then mesh"), ("insight", "Bronze reads well at 16px"), ("lore", "the soup goblin"),
                     ("house_rule", "No jargon on the canvas"), ("runtime_log", "[failure] image_engine:generate - CUDA OOM")):
        code, _, res = call(server + "/api/cora/mind", "POST", {"channel": ch, "body": body, "source": "bedrock_forge", "importance": 0.5})
        assert code == 200 and res["saved"] is True and res["channel"] == ch
    assert note_count(tmp_path) == 0                                        # not one Cora entry in the engineering notes
    assert call(server + "/api/cora/mind", "POST", {"channel": "thought", "body": "Plan: views, then mesh"})[2]["duplicate"] is True
    code, _, data = call(server + "/api/cora/mind?channel=insight")
    assert [e["body"] for e in data["entries"]] == ["Bronze reads well at 16px"] and data["counts"]["thought"] == 1
    assert [e["channel"] for e in call(server + "/api/cora/mind?q=goblin")[2]["entries"]] == ["lore"]
    assert call(server + "/api/cora/mind?q=100%25")[2]["entries"] == []     # LIKE wildcards in a query are literal
    assert call(server + "/api/cora/mind", "POST", {"channel": "notes", "body": "x"})[0] == 400
    assert call(server + "/api/cora/mind?channel=bogus")[0] == 400
    assert call(server + "/api/rag/query?q=goblin")[2] == {"docs": [], "notes": []}    # the engineering search never sees her mind
    logs = call(server + "/api/logs")[2]
    assert logs["cora_mind"]["lore"] == 1 and logs["recent_notes"] == []


def test_cora_mind_delete_and_cors(server):
    eid = call(server + "/api/cora/mind", "POST", {"channel": "thought", "body": "forget me"})[2]["id"]
    assert call(server + f"/api/cora/mind/{eid}", "DELETE")[2]["deleted"] == 1
    assert call(server + f"/api/cora/mind/{eid}", "DELETE")[2]["deleted"] == 0
    assert call(server + "/api/cora/mind/abc", "DELETE")[0] == 400
    assert call(server + "/api/cora/mind", "POST", {"channel": "thought", "body": "x"}, origin="https://evil.example")[0] == 403
    assert call(server + "/api/cora/mind/1", "DELETE", origin="https://evil.example")[0] == 403
    req = urllib.request.Request(server + "/api/cora/mind/1", method="OPTIONS", headers={"Origin": "chrome-extension://abc", "Access-Control-Request-Method": "DELETE"})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert "DELETE" in r.headers["Access-Control-Allow-Methods"]


def test_cora_tagged_writes_are_redirected_out_of_notes(server, tmp_path):
    res = call(server + "/api/write", "POST", {"tag": "feature_failure", "body": "[failure] mesh:build - boom"})[2]
    assert res["redirected"] == "cora_mind" and res["channel"] == "runtime_log"
    assert call(server + "/api/write", "POST", {"tag": "cora_banter_and_lore", "body": "[joke] goblin"})[2]["channel"] == "lore"
    assert call(server + "/api/write", "POST", {"tag": "release:bedrock-forge-mcp", "body": "f1020dc harness"})[2]["saved"] is True
    assert note_count(tmp_path) == 1                                        # only the engineering release note
    assert RS.cora_channel_for_tag("cora-persona-and-voice") == "house_rule" and RS.cora_channel_for_tag("coral-reef") is None


def test_migrate_moves_old_cora_notes_out_once(server, tmp_path):
    import sqlite3
    RS.ensure_db().close()
    conn = sqlite3.connect(tmp_path / "rag.db")
    for tag, body in (("feature_failure", "[failure] a:b - c"), ("cora_knowledge_bank", "[insight] keep UVs clean"), ("cora-persona-and-voice", "Cora is warm"),
                      ("repo-map", "bridge/ holds the bus"), ("coral-reef-shader", "water caustics")):
        conn.execute("INSERT INTO notes(tag, body, created_at) VALUES (?, ?, '2026-01-01T00:00:00+00:00')", (tag, body))
    conn.commit()
    conn.close()
    dry = call(server + "/api/cora/mind/migrate", "POST", {"dry_run": True})[2]
    assert dry["would_move"] == 3 and dry["moved"] == 0 and note_count(tmp_path) == 5
    done = call(server + "/api/cora/mind/migrate", "POST", {})[2]
    assert done["moved"] == 3 and done["by_channel"] == {"runtime_log": 1, "insight": 1, "house_rule": 1}
    assert note_count(tmp_path) == 2
    tags = {n["tag"] for n in call(server + "/api/search")[2]["notes"]}
    assert tags == {"repo-map", "coral-reef-shader"}
    moved = call(server + "/api/cora/mind?limit=10")[2]["entries"]
    assert {e["source"] for e in moved} == {"migrated:feature_failure", "migrated:cora_knowledge_bank", "migrated:cora-persona-and-voice"}
    assert all(e["created_at"].startswith("2026-01-01") for e in moved)
    assert call(server + "/api/cora/mind/migrate", "POST", {})[2]["moved"] == 0    # one-time: a second run finds nothing


def test_console_has_the_cora_mind_section(server):
    with urllib.request.urlopen(server + "/", timeout=5) as r:
        html = r.read().decode()
    assert "4. Cora Mind, Thoughts &amp; Knowledge Section" in html
    assert all(f'["{p}"' in html for p in ("All", "Thoughts", "Insights", "Lore", "Logs"))


def test_hyphenated_and_operator_queries_never_drop_the_connection(server):
    call(server + "/api/write", "POST", {"tag": "canonical-stack-manual", "body": "GPU RTX 5070 sequential mode, llama_vk -ngl 99"})
    call(server + "/api/write", "POST", {"tag": "repo-map", "body": "the stack manual lives in canonical notes"})
    for q in ("canonical-stack-manual", "agent-workflow-and-stack-ops", "NOT AND OR", "a:b", "(x", "llama_vk*", 'say "hi'):
        code, _, data = call(server + "/api/rag/query?q=" + urllib.request.quote(q))
        assert code == 200 and isinstance(data["notes"], list), q
    data = call(server + "/api/rag/query?q=canonical-stack-manual")[2]
    assert data["notes"][0]["tag"] == "canonical-stack-manual"                    # an exact tag comes first
    assert RS.fts_query('canonical-stack-manual "x') == '"canonical-stack-manual" "x"'


def test_activity_log_is_trimmed(tmp_path, monkeypatch):
    monkeypatch.setattr(RS, "ACTIVITY_LOG_PATH", tmp_path / "a.jsonl")
    monkeypatch.setattr(RS, "MAX_ACTIVITY", 20)
    for i in range(200):
        RS.log_mule_activity("write_note", {"i": i, "pad": "x" * 300})
    lines = (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 60 and json.loads(lines[-1])["details"]["i"] == 199
    assert RS.get_recent_activity(5)[-1]["details"]["i"] == 199
