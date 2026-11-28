"""Mule local RAG + bus console on 127.0.0.1:8765.

GET  /api/search?q=, /api/index, /api/logs?limit=   notes / docs, the index manifest, and the activity log (data/mule_activity.jsonl,
                                                    newest last, trimmed to MAX_ACTIVITY lines) with recent notes and the bridge DLQ tail
POST /api/write, /api/delete, /api/dedupe, /api/bus
Browsers: only this console, the Bedrock Forge workbench / Cora daemon (:8770 / :8771) and Chrome extensions may call it (other origins get 403),
so a random web page cannot read or write your notes.
"""
import json
import os
import sqlite3
import subprocess
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
DB_PATH = REPO_ROOT / "rag" / "workspace_rag.db"
ACTIVITY_LOG_PATH = REPO_ROOT / "data" / "mule_activity.jsonl"
HOST = "127.0.0.1"
PORT = 8765
MAX_ACTIVITY = 2000                       # lines kept in mule_activity.jsonl
MAX_LOG_LIMIT = 200
ALLOWED_ORIGINS = {f"http://{h}:{p}" for h in ("127.0.0.1", "localhost") for p in (8765, 8770, 8771)}
_ACTIVITY_LOCK = threading.Lock()


def origin_allowed(origin):
    """No Origin header (curl, httpx, the forge) or a known local page / Chrome extension."""
    return not origin or origin in ALLOWED_ORIGINS or origin.startswith("chrome-extension://")


def dlq_path():
    return Path(os.environ.get("MULE_DLQ") or (REPO_ROOT / "bridge" / "dlq.jsonl"))


def log_mule_activity(event_type: str, details: dict):
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event_type,
        "details": details,
    }
    try:
        with _ACTIVITY_LOCK:
            ACTIVITY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(ACTIVITY_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            if ACTIVITY_LOG_PATH.stat().st_size > MAX_ACTIVITY * 400:            # trim now and then, not on every write
                with open(ACTIVITY_LOG_PATH, "r", encoding="utf-8") as f:
                    keep = deque(f, maxlen=MAX_ACTIVITY)
                with open(ACTIVITY_LOG_PATH, "w", encoding="utf-8") as f:
                    f.writelines(keep)
    except Exception:
        pass

def ensure_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(repo, path, content, updated_at)")
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS notes USING fts5(tag, body, created_at)")
    conn.commit()
    return conn

def get_index_manifest():
    conn = ensure_db()
    repos = conn.execute(
        "SELECT repo, COUNT(*) AS files, MAX(updated_at) FROM docs GROUP BY repo ORDER BY repo"
    ).fetchall()
    tags = conn.execute(
        "SELECT tag, COUNT(*) AS entries, MAX(created_at) FROM notes GROUP BY tag ORDER BY MAX(created_at) DESC"
    ).fetchall()
    conn.close()
    return {
        "db_path": str(DB_PATH),
        "repos": [{"repo": r[0], "files": r[1], "updated_at": r[2]} for r in repos],
        "tags": [{"tag": t[0], "entries": t[1], "last_updated": t[2]} for t in tags],
    }

def query_rag(q: str, limit: int = 25):
    conn = ensure_db()
    safe_q = " ".join(w for w in q.replace('"', "").split() if w)
    if not safe_q:
        recent = conn.execute("SELECT rowid, tag, body, created_at FROM notes ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        conn.close()
        return {"docs": [], "notes": [{"id": r[0], "tag": r[1], "body": r[2], "created_at": r[3]} for r in recent]}
    doc_rows = conn.execute(
        "SELECT repo, path, snippet(docs, 2, '[', ']', '...', 36) FROM docs WHERE docs MATCH ? LIMIT ?",
        (safe_q, limit),
    ).fetchall()
    note_rows = conn.execute(
        "SELECT rowid, tag, body, created_at FROM notes WHERE notes MATCH ? ORDER BY rowid DESC LIMIT ?",
        (safe_q, limit),
    ).fetchall()
    conn.close()
    return {
        "docs": [{"repo": r[0], "path": r[1], "snippet": r[2]} for r in doc_rows],
        "notes": [{"id": r[0], "tag": r[1], "body": r[2], "created_at": r[3]} for r in note_rows],
    }

def write_note(tag: str, body: str):
    clean_tag = (tag or "general").strip()
    clean_body = body.strip()
    if not clean_body:
        return {"ok": False, "error": "Empty body ignored"}
    conn = ensure_db()
    existing = conn.execute(
        "SELECT rowid, created_at FROM notes WHERE tag = ? AND body = ? LIMIT 1",
        (clean_tag, clean_body),
    ).fetchone()
    if existing:
        conn.close()
        return {"ok": True, "saved": False, "duplicate": True, "id": existing[0], "tag": clean_tag, "created_at": existing[1]}
    ts = datetime.now(timezone.utc).isoformat()
    cur = conn.execute("INSERT INTO notes(tag, body, created_at) VALUES (?, ?, ?)", (clean_tag, clean_body, ts))
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    log_mule_activity("write_note", {"id": new_id, "tag": clean_tag, "body_snippet": clean_body[:80]})
    return {"ok": True, "saved": True, "id": new_id, "tag": clean_tag, "created_at": ts}

def delete_note(note_id: int):
    conn = ensure_db()
    cur = conn.execute("DELETE FROM notes WHERE rowid = ?", (int(note_id),))
    deleted = cur.rowcount
    conn.commit()
    conn.close()
    return {"ok": True, "deleted": deleted, "id": int(note_id)}

def dedupe_notes():
    conn = ensure_db()
    rows = conn.execute("SELECT rowid, tag, body FROM notes ORDER BY rowid DESC").fetchall()
    seen = set()
    to_delete = []
    for rowid, tag, body in rows:
        key = (tag.strip(), body.strip())
        if key in seen:
            to_delete.append((rowid,))
        else:
            seen.add(key)
    if to_delete:
        conn.executemany("DELETE FROM notes WHERE rowid = ?", to_delete)
        conn.commit()
    conn.close()
    return {"ok": True, "removed_duplicates": len(to_delete)}

def _tail_jsonl(path: Path, limit: int) -> list:
    """The last `limit` JSON lines of a file (a corrupt line is skipped, a missing file is [])."""
    if limit <= 0 or not path.is_file():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            tail = deque((ln for ln in f if ln.strip()), maxlen=limit)
    except OSError:
        return []
    out = []
    for ln in tail:
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def get_recent_activity(limit: int = 50) -> list:
    return _tail_jsonl(ACTIVITY_LOG_PATH, limit)


def get_dlq_tail(limit: int = 10) -> list:
    """Bus tasks that used up their NAK retries, trimmed to what a reader needs."""
    return [{"ts": d.get("ts"), "kind": d.get("kind"), "file": Path(str(d.get("file") or "")).name, "lines": d.get("lines"),
             "instruction": str(d.get("instruction") or "")[:120]} for d in _tail_jsonl(dlq_path(), limit) if isinstance(d, dict)]


def logs_payload(limit: int = 50) -> dict:
    limit = max(1, min(MAX_LOG_LIMIT, int(limit)))
    conn = ensure_db()
    notes = conn.execute("SELECT rowid, tag, body, created_at FROM notes ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    activity = get_recent_activity(limit)
    return {
        "activity": activity,
        "errors": [a for a in activity if isinstance(a, dict) and (a.get("event") == "error" or (a.get("details") or {}).get("status") in ("rejected", "error"))],
        "recent_notes": [{"id": r[0], "tag": r[1], "body": r[2], "created_at": r[3]} for r in notes],
        "dlq": get_dlq_tail(10),
        "manifest": get_index_manifest(),
    }

def dispatch_mule_block(raw_block: str):
    line = raw_block.strip()
    try:
        line.encode("ascii")
    except UnicodeEncodeError:
        return {"ok": False, "gate": "ASCII_CHECK", "error": "Mule block must be pure ASCII single-line JSON"}
    try:
        parsed = json.loads(line)
    except Exception as exc:
        return {"ok": False, "gate": "JSON_PARSE", "error": str(exc)}
    try:
        from mule.validator import MuleValidator
        res = MuleValidator().validate_raw(line)
        log_mule_activity("dispatch_bus", {"status": "validated", "summary": str(res)[:80]})
        return {"ok": True, "gate": "MuleValidator", "validated": str(res), "block": parsed}
    except ImportError:
        log_mule_activity("dispatch_bus", {"status": "json_fallback"})
        return {"ok": True, "gate": "JSON_ONLY_FALLBACK", "block": parsed}
    except Exception as exc:
        log_mule_activity("dispatch_bus", {"status": "rejected", "gate": "MuleValidator", "error": str(exc)[:200]})
        return {"ok": False, "gate": "MuleValidator", "error": str(exc)}

HTML_CONSOLE = """<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Mule Local RAG & Bus Console</title>
<style>
  body { font-family: Consolas, monospace; background: #0d1117; color: #e6edf3; padding: 16px; max-width: 920px; margin: auto; }
  h2 { color: #58a6ff; margin-top: 0; }
  h3 { color: #79c0ff; margin: 14px 0 6px 0; font-size: 13px; }
  .box { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px; margin-bottom: 10px; }
  .note-card { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 10px; margin: 8px 0; }
  .note-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 12px; color: #8b949e; }
  .note-body { white-space: pre-wrap; font-size: 12px; color: #e6edf3; }
  .pill { display: inline-block; background: #21262d; border: 1px solid #388bfd; color: #79c0ff; padding: 3px 8px; border-radius: 12px; margin: 3px 6px 3px 0; cursor: pointer; font-size: 12px; }
  .pill:hover { background: #1f6feb; color: #fff; }
  .repo-badge { display: inline-block; background: #0d1117; border: 1px solid #30363d; padding: 3px 8px; border-radius: 4px; margin: 3px 6px 3px 0; font-size: 12px; color: #3fb950; }
  input, textarea, button { width: 100%; box-sizing: border-box; background: #161b22; color: #e6edf3; border: 1px solid #30363d; border-radius: 4px; padding: 8px; margin: 5px 0; font-family: inherit; }
  button { background: #238636; border-color: #2ea043; font-weight: bold; cursor: pointer; }
  button.sec { background: #1f6feb; border-color: #388bfd; }
  button.del { width: auto; background: #da3633; border-color: #f85149; padding: 3px 8px; font-size: 11px; margin: 0; }
  .row-btns { display: flex; gap: 8px; }
  pre { background: #010409; border: 1px solid #21262d; padding: 12px; border-radius: 6px; white-space: pre-wrap; max-height: 260px; overflow-y: auto; }
</style></head>
<body>
  <h2>MULE SOVEREIGN RAG & BUS CONSOLE (127.0.0.1:8765)</h2>

  <div class="box">
    <strong>DATABASE INDEX MANIFEST</strong>
    <div id="repoList" style="margin-top:6px;">Loading repos...</div>
    <div id="tagList" style="margin-top:6px;">Loading tags...</div>
    <div class="row-btns" style="margin-top:6px;">
      <button id="btnReindex" class="sec" onclick="doReindex()">Refresh & Reindex All Repos</button>
      <button id="btnDedupe" class="sec" onclick="doDedupe()">Deduplicate Exact Notes</button>
    </div>
  </div>

  <h3>1. Retrieve & Manage Stored Notes</h3>
  <input id="q" placeholder="Search query or click any tag pill above (blank = all recent)..." />
  <button id="btnSearch" onclick="doSearch()">Retrieve RAG Context</button>
  <div id="notesList"></div>

  <h3>2. Store Persistent Memory Note</h3>
  <input id="tag" placeholder="Tag (e.g. architecture, minecraft, schema)" />
  <textarea id="body" rows="3" placeholder="Memory payload to store permanently on disk..."></textarea>
  <button id="btnSave" onclick="doSave()">Store Memory to Disk</button>

  <h3>3. Mule Gate & Bus Dispatch (Single-Line ASCII JSON)</h3>
  <textarea id="muleBlock" rows="2" placeholder='{"src":"10.1.0.2","dst":"10.3.1.0","op":"ping"}'></textarea>
  <button id="btnBus" class="sec" onclick="doBus()">Validate & Dispatch Mule Block</button>

  <pre id="out">Ready.</pre>
<script>
async function loadIndex() {
  const res = await fetch('/api/index');
  const data = await res.json();
  const repoDiv = document.getElementById('repoList');
  repoDiv.innerHTML = data.repos.length
    ? data.repos.map(r => `<span class="repo-badge">${r.repo}: ${r.files} files</span>`).join('')
    : '<span style="color:#8b949e">No repos indexed yet.</span>';

  const tagDiv = document.getElementById('tagList');
  tagDiv.innerHTML = data.tags.length
    ? 'Tags: ' + data.tags.map(t => `<span class="pill" onclick="searchTag('${t.tag}')">${t.tag} (${t.entries})</span>`).join('')
    : '<span style="color:#8b949e">No memory tags saved yet.</span>';
}
function searchTag(t) {
  document.getElementById('q').value = t;
  doSearch();
}
function renderNotes(notes) {
  const box = document.getElementById('notesList');
  if (!notes || !notes.length) { box.innerHTML = ''; return; }
  box.innerHTML = notes.map(n => `
    <div class="note-card">
      <div class="note-head">
        <span><strong>#${n.id} [${n.tag}]</strong> &middot; ${n.created_at}</span>
        <button class="del" onclick="doDelete(${n.id})">Delete #${n.id}</button>
      </div>
      <div class="note-body"></div>
    </div>
  `).join('');
  const bodies = box.querySelectorAll('.note-body');
  notes.forEach((n, idx) => { bodies[idx].textContent = n.body; });
}
async function doSearch() {
  const q = encodeURIComponent(document.getElementById('q').value);
  const res = await fetch('/api/search?q=' + q);
  const data = await res.json();
  renderNotes(data.notes);
  document.getElementById('out').textContent = JSON.stringify(data, null, 2);
}
async function doDelete(id) {
  const res = await fetch('/api/delete', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({id})
  });
  document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
  await loadIndex();
  await doSearch();
}
async function doDedupe() {
  const res = await fetch('/api/dedupe', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' });
  document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
  await loadIndex();
  await doSearch();
}
async function doSave() {
  const tag = document.getElementById('tag').value;
  const body = document.getElementById('body').value;
  const res = await fetch('/api/write', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({tag, body})
  });
  document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
  await loadIndex();
  await doSearch();
}
async function doReindex() {
  document.getElementById('out').textContent = 'Reindexing repos...';
  const res = await fetch('/api/reindex');
  document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
  await loadIndex();
}
async function doBus() {
  const block = document.getElementById('muleBlock').value;
  const res = await fetch('/api/bus', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({block})
  });
  document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
}
loadIndex();
doSearch();
</script>
</body></html>"""

class RagHandler(BaseHTTPRequestHandler):
    def _send(self, code: int, content_type: str, data: bytes):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        origin = self.headers.get("Origin")
        if origin and origin_allowed(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code: int, obj) -> None:
        self._send(code, "application/json", json.dumps(obj, indent=2).encode("utf-8"))

    def _refuse_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin_allowed(origin):
            return False
        log_mule_activity("error", {"status": "rejected", "reason": "origin not allowed", "origin": origin[:80], "path": self.path[:80]})
        self._json(403, {"error": "origin not allowed"})
        return True

    def do_OPTIONS(self):
        origin = self.headers.get("Origin")
        if not origin_allowed(origin):
            self._json(403, {"error": "origin not allowed"})
            return
        self.send_response(204)
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def do_GET(self):
        if self._refuse_origin():
            return
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(200, "text/html; charset=utf-8", HTML_CONSOLE.encode("utf-8"))
        elif parsed.path == "/api/index":
            self._send(200, "application/json", json.dumps(get_index_manifest(), indent=2).encode("utf-8"))
        elif parsed.path == "/api/search":
            q = parse_qs(parsed.query).get("q", [""])[0]
            self._send(200, "application/json", json.dumps(query_rag(q), indent=2).encode("utf-8"))
        elif parsed.path == "/api/logs":
            try:
                limit = int(parse_qs(parsed.query).get("limit", ["50"])[0])
            except ValueError:
                limit = 50
            self._json(200, logs_payload(limit))
        elif parsed.path == "/api/reindex":
            res = subprocess.run([sys.executable, str(REPO_ROOT / "rag" / "indexer.py")], check=False)
            log_mule_activity("reindex", {"status": "ok" if res.returncode == 0 else "error", "exit_code": res.returncode})
            self._send(200, "application/json", json.dumps({"ok": res.returncode == 0, "reindexed": res.returncode == 0}).encode("utf-8"))
        else:
            self._send(404, "application/json", b'{"error":"not found"}')

    def do_POST(self):
        if self._refuse_origin():
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("body must be a JSON object")
        except (ValueError, UnicodeDecodeError) as exc:
            log_mule_activity("error", {"status": "rejected", "path": self.path[:80], "error": f"bad request body: {exc}"[:200]})
            self._json(400, {"ok": False, "error": "body must be a JSON object"})
            return
        routes = {"/api/write": lambda: write_note(str(payload.get("tag", "memory")), str(payload.get("body", ""))),
                  "/api/delete": lambda: delete_note(int(payload.get("id"))),
                  "/api/dedupe": dedupe_notes,
                  "/api/bus": lambda: dispatch_mule_block(str(payload.get("block", "")))}
        fn = routes.get(self.path)
        if fn is None:
            self._send(404, "application/json", b'{"error":"not found"}')
            return
        try:
            self._json(200, fn())
        except (TypeError, ValueError) as exc:
            log_mule_activity("error", {"status": "rejected", "path": self.path, "error": str(exc)[:200]})
            self._json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            log_mule_activity("error", {"status": "error", "path": self.path, "error": str(exc)[:200]})
            self._json(500, {"ok": False, "error": "the RAG server hit an error; see /api/logs"})

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    print(f"Mule Local RAG & Bus Console running at http://{HOST}:{PORT}/")
    ThreadingHTTPServer((HOST, PORT), RagHandler).serve_forever()       # a slow reindex no longer blocks searches
