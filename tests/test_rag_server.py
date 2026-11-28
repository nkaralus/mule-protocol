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


def test_activity_log_is_trimmed(tmp_path, monkeypatch):
    monkeypatch.setattr(RS, "ACTIVITY_LOG_PATH", tmp_path / "a.jsonl")
    monkeypatch.setattr(RS, "MAX_ACTIVITY", 20)
    for i in range(200):
        RS.log_mule_activity("write_note", {"i": i, "pad": "x" * 300})
    lines = (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 60 and json.loads(lines[-1])["details"]["i"] == 199
    assert RS.get_recent_activity(5)[-1]["details"]["i"] == 199
