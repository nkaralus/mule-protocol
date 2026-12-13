"""Mule local RAG + bus console on 127.0.0.1:8765.

GET  /api/search?q=, /api/index, /api/logs?limit=   notes / docs, the index manifest, and the activity log (data/mule_activity.jsonl,
                                                    newest last, trimmed to MAX_ACTIVITY lines) with recent notes and the bridge DLQ tail
GET  /api/rag/query?q=                              read-only engineering search (docs + notes; never Cora's mind)
POST /api/write, /api/delete, /api/dedupe, /api/bus
Cora's mind (table `cora_entries`, channels thought | insight | lore | house_rule | runtime_log), kept apart from the engineering `notes`:
GET /api/cora/mind?channel=&q=&limit=, POST /api/cora/mind {channel, body, source, importance}, DELETE /api/cora/mind/{id}
(or POST /api/cora/mind/delete {id}), POST /api/cora/mind/migrate {dry_run} moves old `feature_failure` / `cora_*` / `cora-*` notes over.
A /api/write with one of those tags is stored in her mind instead of `notes`.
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
BUS_TEST_DB_PATH = REPO_ROOT / "data" / "bus_test_rag.sqlite"
ACTIVITY_LOG_PATH = REPO_ROOT / "data" / "mule_activity.jsonl"
HOST = "127.0.0.1"
PORT = 8765
MAX_ACTIVITY = 2000                       # lines kept in mule_activity.jsonl
MAX_LOG_LIMIT = 200
ALLOWED_ORIGINS = {f"http://{h}:{p}" for h in ("127.0.0.1", "localhost") for p in (8765, 8768, 8770, 8771)}
_ACTIVITY_LOCK = threading.Lock()


def query_bus_test_rag(collection: str = "all") -> dict:
    if not BUS_TEST_DB_PATH.exists():
        return {"ok": False, "error": "bus_test_rag.sqlite not found"}
    conn = sqlite3.connect(str(BUS_TEST_DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        out = {"ok": True}
        if collection in ("all", "telemetry_events"):
            out["telemetry_events"] = [dict(r) for r in conn.execute(
                "SELECT * FROM telemetry_events ORDER BY event_id DESC LIMIT 100"
            ).fetchall()]
        if collection in ("all", "context_checkpoints"):
            out["context_checkpoints"] = [dict(r) for r in conn.execute(
                "SELECT * FROM context_checkpoints ORDER BY checkpoint_id DESC LIMIT 100"
            ).fetchall()]
        return out
    finally:
        conn.close()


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
    conn.execute("""CREATE TABLE IF NOT EXISTS cora_entries (id INTEGER PRIMARY KEY AUTOINCREMENT, channel TEXT NOT NULL, body TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'cora', importance REAL NOT NULL DEFAULT 1.0, created_at TEXT NOT NULL)""")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_cora_channel ON cora_entries(channel, id)")
    conn.commit()
    return conn


# ----------------------------------------------------------------------------- Cora's mind: her own store, never the engineering `notes`
CORA_CHANNELS = ("thought", "insight", "lore", "house_rule", "runtime_log")
MAX_CORA_BODY = 4000
MAX_CORA_LIMIT = 500
# Old Bedrock Forge builds mirrored Cora into `notes` under these tags. They are routed to her mind instead (and migrated out by /api/cora/mind/migrate).
CORA_TAG_CHANNEL = {"feature_failure": "runtime_log", "cora_banter_and_lore": "lore", "cora_sop": "house_rule",
                    "cora_knowledge_bank": "insight", "cora_thoughts": "thought", "cora_thought": "thought"}


def cora_channel_for_tag(tag: str):
    """The mind channel for a Cora tag, or None for an engineering tag. `cora_*` / `cora-*` and `feature_failure` belong to Cora."""
    t = (tag or "").strip().lower()
    if t in CORA_TAG_CHANNEL:
        return CORA_TAG_CHANNEL[t]
    if t.startswith(("cora_", "cora-")):
        return "house_rule" if any(w in t for w in ("persona", "voice", "rule", "sop")) else "insight"
    return None


def _cora_row(r) -> dict:
    return {"id": r[0], "channel": r[1], "body": r[2], "source": r[3], "importance": r[4], "created_at": r[5]}


def write_cora_entry(channel: str, body: str, source: str = "cora", importance=1.0, created_at=None, conn=None) -> dict:
    channel = str(channel or "").strip().lower()
    if channel not in CORA_CHANNELS:
        raise ValueError(f"channel must be one of {', '.join(CORA_CHANNELS)}")
    clean = str(body or "").strip()[:MAX_CORA_BODY]
    if not clean:
        return {"ok": False, "error": "Empty body ignored"}
    imp = max(0.0, min(5.0, float(importance if importance is not None else 1.0)))
    src = str(source or "cora").strip()[:80] or "cora"
    own = conn is None
    conn = conn or ensure_db()
    try:
        dup = conn.execute("SELECT id, created_at FROM cora_entries WHERE channel = ? AND body = ? LIMIT 1", (channel, clean)).fetchone()
        if dup:
            return {"ok": True, "saved": False, "duplicate": True, "id": dup[0], "channel": channel, "created_at": dup[1]}
        ts = created_at or datetime.now(timezone.utc).isoformat()
        cur = conn.execute("INSERT INTO cora_entries(channel, body, source, importance, created_at) VALUES (?, ?, ?, ?, ?)", (channel, clean, src, imp, ts))
        if own:
            conn.commit()
        new_id = cur.lastrowid
    finally:
        if own:
            conn.close()
    if own:
        log_mule_activity("cora_mind_write", {"id": new_id, "channel": channel, "source": src})
    return {"ok": True, "saved": True, "id": new_id, "channel": channel, "source": src, "importance": imp, "created_at": ts}


def list_cora_entries(channel=None, q: str = "", limit: int = 50) -> dict:
    limit = max(1, min(MAX_CORA_LIMIT, int(limit)))
    where, args = [], []
    if channel:
        channel = str(channel).strip().lower()
        if channel not in CORA_CHANNELS:
            raise ValueError(f"channel must be one of {', '.join(CORA_CHANNELS)}")
        where.append("channel = ?")
        args.append(channel)
    for word in [w for w in str(q or "").split() if w][:8]:
        where.append("body LIKE ? ESCAPE '\\'")
        args.append("%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
    sql = "SELECT id, channel, body, source, importance, created_at FROM cora_entries"
    if where:
        sql += " WHERE " + " AND ".join(where)
    conn = ensure_db()
    rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
    counts = dict(conn.execute("SELECT channel, COUNT(*) FROM cora_entries GROUP BY channel").fetchall())
    conn.close()
    return {"entries": [_cora_row(r) for r in rows], "counts": {c: counts.get(c, 0) for c in CORA_CHANNELS}, "channels": list(CORA_CHANNELS)}


def delete_cora_entry(entry_id: int) -> dict:
    conn = ensure_db()
    deleted = conn.execute("DELETE FROM cora_entries WHERE id = ?", (int(entry_id),)).rowcount
    conn.commit()
    conn.close()
    log_mule_activity("cora_mind_delete", {"id": int(entry_id), "deleted": deleted})
    return {"ok": True, "deleted": deleted, "id": int(entry_id)}


def migrate_cora_notes(dry_run: bool = False) -> dict:
    """Move Cora's chatter (`feature_failure`, `cora_*`, `cora-*`) out of the engineering `notes` into `cora_entries`, in one transaction.
    `dry_run` reports what would move and changes nothing."""
    conn = ensure_db()
    rows = [r for r in conn.execute("SELECT rowid, tag, body, created_at FROM notes ORDER BY rowid").fetchall() if cora_channel_for_tag(r[1])]
    plan = [{"note_id": r[0], "tag": r[1], "channel": cora_channel_for_tag(r[1]), "body": r[2][:120]} for r in rows]
    by_channel: dict = {}
    for p in plan:
        by_channel[p["channel"]] = by_channel.get(p["channel"], 0) + 1
    if dry_run or not rows:
        conn.close()
        return {"ok": True, "dry_run": dry_run, "moved": 0, "would_move": len(plan), "by_channel": by_channel, "notes": plan}
    try:
        for rowid, tag, body, created in rows:
            write_cora_entry(cora_channel_for_tag(tag), body, source=f"migrated:{tag}", created_at=created, conn=conn)
            conn.execute("DELETE FROM notes WHERE rowid = ?", (rowid,))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    log_mule_activity("cora_mind_migrate", {"moved": len(rows), "by_channel": by_channel})
    return {"ok": True, "dry_run": False, "moved": len(rows), "by_channel": by_channel, "notes": plan}


def cora_mind_route(method: str, path: str, query: dict, payload: dict):
    """(status, body) for /api/cora/mind*, or None when the path is not Cora's."""
    if path == "/api/cora/mind" and method == "GET":
        try:
            limit = int(query.get("limit", ["50"])[0])
        except ValueError:
            limit = 50
        return 200, list_cora_entries(query.get("channel", [None])[0] or None, query.get("q", [""])[0], limit)
    if path == "/api/cora/mind" and method == "POST":
        return 200, write_cora_entry(payload.get("channel", ""), payload.get("body", ""), payload.get("source", "cora"), payload.get("importance", 1.0))
    if path == "/api/cora/mind/migrate" and method == "POST":
        return 200, migrate_cora_notes(bool(payload.get("dry_run", False)))
    if path == "/api/cora/mind/delete" and method == "POST":
        return 200, delete_cora_entry(int(payload.get("id")))
    if path.startswith("/api/cora/mind/") and method == "DELETE":
        return 200, delete_cora_entry(int(path.rsplit("/", 1)[1]))
    return None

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

def fts_query(q: str) -> str:
    """Every word as a quoted FTS5 phrase, so '-', ':', '*', AND / OR / NOT and parentheses in a query (e.g. a tag like canonical-stack-manual)
    are searched as text instead of being parsed as FTS syntax (which raised and dropped the connection)."""
    words = [w.replace('"', "") for w in str(q or "").split()]
    return " ".join(f'"{w}"' for w in words if w)


def query_rag(q: str, limit: int = 25):
    conn = ensure_db()
    safe_q = fts_query(q)
    if not safe_q:
        recent = conn.execute("SELECT rowid, tag, body, created_at FROM notes ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        conn.close()
        return {"docs": [], "notes": [{"id": r[0], "tag": r[1], "body": r[2], "created_at": r[3]} for r in recent]}
    doc_rows = conn.execute(
        "SELECT repo, path, snippet(docs, 2, '[', ']', '...', 36) FROM docs WHERE docs MATCH ? LIMIT ?",
        (safe_q, limit),
    ).fetchall()
    tagged = conn.execute("SELECT rowid, tag, body, created_at FROM notes WHERE tag = ? ORDER BY rowid DESC", (q.strip(),)).fetchall()   # an exact tag first
    note_rows = conn.execute(
        "SELECT rowid, tag, body, created_at FROM notes WHERE notes MATCH ? ORDER BY rowid DESC LIMIT ?",
        (safe_q, limit),
    ).fetchall()
    conn.close()
    seen, notes = set(), []
    for r in list(tagged) + list(note_rows):
        if r[0] not in seen:
            seen.add(r[0])
            notes.append({"id": r[0], "tag": r[1], "body": r[2], "created_at": r[3]})
    return {
        "docs": [{"repo": r[0], "path": r[1], "snippet": r[2]} for r in doc_rows],
        "notes": notes[:limit],
    }

def write_note(tag: str, body: str):
    clean_tag = (tag or "general").strip()
    clean_body = body.strip()
    if not clean_body:
        return {"ok": False, "error": "Empty body ignored"}
    channel = cora_channel_for_tag(clean_tag)
    if channel:                                                         # Cora's chatter never lands in the engineering notes, whoever sends it
        res = write_cora_entry(channel, clean_body, source=f"tag:{clean_tag}")
        return {**res, "tag": clean_tag, "redirected": "cora_mind"}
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
        "cora_mind": list_cora_entries(limit=1)["counts"],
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

  <h3>4. Cora Mind, Thoughts &amp; Knowledge Section</h3>
  <div class="box">
    <div style="font-size:12px;color:#8b949e;margin-bottom:6px;">Cora's own store (table <code>cora_entries</code>), kept apart from the repo notes above. Prune it here without touching engineering memory.</div>
    <div id="mindPills"></div>
    <input id="mindQ" placeholder="Search Cora's mind (blank = newest)..." onkeydown="if(event.key==='Enter') loadMind()" />
    <div class="row-btns">
      <button class="sec" onclick="loadMind()">Show Cora's Entries</button>
      <button class="sec" onclick="doMigrate()">Move Cora Notes Out of Repo RAG</button>
    </div>
    <div id="mindList"></div>
  </div>
<script>
const MIND_PILLS = [["All", ""], ["Thoughts", "thought"], ["Insights", "insight"], ["Lore", "lore"], ["Rules", "house_rule"], ["Logs", "runtime_log"]];
let mindChannel = "";
function drawMindPills(counts) {
  const total = Object.values(counts || {}).reduce((a, b) => a + b, 0);
  document.getElementById('mindPills').innerHTML = MIND_PILLS.map(([label, ch]) =>
    `<span class="pill" style="${ch === mindChannel ? 'background:#1f6feb;color:#fff' : ''}" onclick="setMind('${ch}')">${label} (${ch ? (counts || {})[ch] || 0 : total})</span>`).join('');
}
function setMind(ch) { mindChannel = ch; loadMind(); }
async function loadMind() {
  const q = encodeURIComponent(document.getElementById('mindQ').value);
  const res = await fetch('/api/cora/mind?limit=100&q=' + q + (mindChannel ? '&channel=' + mindChannel : ''));
  const data = await res.json();
  drawMindPills(data.counts);
  const box = document.getElementById('mindList');
  const rows = data.entries || [];
  if (!rows.length) { box.innerHTML = '<div style="color:#8b949e;font-size:12px;margin-top:6px;">Nothing here yet.</div>'; return; }
  box.innerHTML = rows.map(e => `
    <div class="note-card">
      <div class="note-head">
        <span><strong>#${e.id} [${e.channel}]</strong> &middot; <span class="src"></span> &middot; importance ${e.importance} &middot; ${e.created_at}</span>
        <button class="del" onclick="doMindDelete(${e.id})">Forget #${e.id}</button>
      </div>
      <div class="note-body"></div>
    </div>`).join('');
  box.querySelectorAll('.note-body').forEach((el, i) => { el.textContent = rows[i].body; });
  box.querySelectorAll('.src').forEach((el, i) => { el.textContent = rows[i].source; });
}
async function doMindDelete(id) {
  const res = await fetch('/api/cora/mind/' + id, { method: 'DELETE' });
  document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
  await loadMind();
}
async function doMigrate() {
  const post = (dry) => fetch('/api/cora/mind/migrate', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({dry_run: dry}) }).then(r => r.json());
  const preview = await post(true);
  document.getElementById('out').textContent = JSON.stringify(preview, null, 2);
  if (!preview.would_move) { document.getElementById('out').textContent = 'The repo notes are already clean: no Cora notes to move.'; return; }
  if (!confirm(`Move ${preview.would_move} Cora note(s) out of the repo notes into Cora's mind?`)) return;
  document.getElementById('out').textContent = JSON.stringify(await post(false), null, 2);
  await loadIndex(); await doSearch(); await loadMind();
}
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
loadMind();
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
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()

    def do_GET(self):
        if self._refuse_origin():
            return
        try:
            self._get()
        except Exception as exc:                                        # never drop the connection: answer and log it
            log_mule_activity("error", {"status": "error", "path": self.path[:80], "error": str(exc)[:200]})
            self._json(500, {"ok": False, "error": "the RAG server hit an error; see /api/logs"})

    def _get(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(200, "text/html; charset=utf-8", HTML_CONSOLE.encode("utf-8"))
        elif parsed.path == "/api/index":
            self._send(200, "application/json", json.dumps(get_index_manifest(), indent=2).encode("utf-8"))
        elif parsed.path in ("/api/search", "/api/rag/query"):         # /api/rag/query: the read-only engineering search Cora uses for repo facts
            q = parse_qs(parsed.query).get("q", [""])[0]
            self._send(200, "application/json", json.dumps(query_rag(q), indent=2).encode("utf-8"))
        elif parsed.path.startswith("/api/cora/mind"):
            self._cora("GET", parsed.path, parse_qs(parsed.query), {})
        elif parsed.path == "/api/logs":
            try:
                limit = int(parse_qs(parsed.query).get("limit", ["50"])[0])
            except ValueError:
                limit = 50
            self._json(200, logs_payload(limit))
        elif parsed.path == "/api/bus_test":
            self._json(200, query_bus_test_rag("all"))
        elif parsed.path == "/api/bus_test/telemetry":
            self._json(200, query_bus_test_rag("telemetry_events"))
        elif parsed.path == "/api/bus_test/checkpoints":
            self._json(200, query_bus_test_rag("context_checkpoints"))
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
        if self.path.startswith("/api/cora/mind"):
            self._cora("POST", urlparse(self.path).path, {}, payload)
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

    def do_DELETE(self):
        if self._refuse_origin():
            return
        path = urlparse(self.path).path
        if not path.startswith("/api/cora/mind/"):
            self._send(404, "application/json", b'{"error":"not found"}')
            return
        self._cora("DELETE", path, {}, {})

    def _cora(self, method: str, path: str, query: dict, payload: dict) -> None:
        try:
            res = cora_mind_route(method, path, query, payload)
        except (TypeError, ValueError) as exc:
            log_mule_activity("error", {"status": "rejected", "path": path[:80], "error": str(exc)[:200]})
            self._json(400, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:
            log_mule_activity("error", {"status": "error", "path": path[:80], "error": str(exc)[:200]})
            self._json(500, {"ok": False, "error": "the RAG server hit an error; see /api/logs"})
            return
        if res is None:
            self._send(404, "application/json", b'{"error":"not found"}')
            return
        self._json(*res)

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    print(f"Mule Local RAG & Bus Console running at http://{HOST}:{PORT}/")
    ThreadingHTTPServer((HOST, PORT), RagHandler).serve_forever()       # a slow reindex no longer blocks searches
