import json
import msvcrt
import os
import sqlite3
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Force binary mode on Windows stdin/stdout so \n doesn't corrupt 32-bit length headers
msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
DB_PATH = REPO_ROOT / "rag" / "workspace_rag.db"

def read_msg():
    raw_len = sys.stdin.buffer.read(4)
    if not raw_len or len(raw_len) < 4:
        return None
    msg_len = struct.unpack("<I", raw_len)[0]
    raw_data = sys.stdin.buffer.read(msg_len)
    return json.loads(raw_data.decode("utf-8"))

def send_msg(payload: dict):
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<I", len(encoded)))
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()

def ensure_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(repo, path, content, updated_at)")
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS notes USING fts5(tag, body, created_at)")
    conn.commit()
    return conn

def query_rag(q: str, limit: int = 8):
    conn = ensure_db()
    safe_q = " ".join(w for w in q.replace('"', "").split() if w)
    if not safe_q:
        return {"docs": [], "notes": []}
    doc_rows = conn.execute(
        "SELECT repo, path, snippet(docs, 2, '[', ']', '...', 32) FROM docs WHERE docs MATCH ? LIMIT ?",
        (safe_q, limit),
    ).fetchall()
    note_rows = conn.execute(
        "SELECT tag, body, created_at FROM notes WHERE notes MATCH ? LIMIT ?",
        (safe_q, limit),
    ).fetchall()
    conn.close()
    return {
        "docs": [{"repo": r[0], "path": r[1], "snippet": r[2]} for r in doc_rows],
        "notes": [{"tag": r[0], "body": r[1], "created_at": r[2]} for r in note_rows],
    }

def write_rag_note(tag: str, body: str):
    conn = ensure_db()
    ts = datetime.now(timezone.utc).isoformat()
    conn.execute("INSERT INTO notes(tag, body, created_at) VALUES (?, ?, ?)", (tag or "general", body, ts))
    conn.commit()
    conn.close()
    return {"saved": True, "tag": tag or "general", "created_at": ts}

def reindex_repos():
    indexer = REPO_ROOT / "rag" / "indexer.py"
    res = subprocess.run([sys.executable, str(indexer)], capture_output=True, text=True, timeout=60)
    return {"returncode": res.returncode, "stdout": res.stdout.strip(), "stderr": res.stderr.strip()}

def validate_with_mule(raw_json_str: str):
    try:
        from mule.validator import MuleValidator
        validator = MuleValidator()
        result = validator.validate_raw(raw_json_str)
        return {"validator": "mule.validator.MuleValidator", "valid": True, "result": str(result)}
    except ImportError:
        parsed = json.loads(raw_json_str)
        return {"validator": "fallback_json_gate", "valid": isinstance(parsed, dict), "result": parsed}
    except Exception as exc:
        return {"validator": "mule.validator.MuleValidator", "valid": False, "error": str(exc)}

def main():
    while True:
        msg = read_msg()
        if msg is None:
            break
        action = msg.get("action", "")
        try:
            if action == "ping":
                send_msg({"ok": True, "repo": str(REPO_ROOT), "db_exists": DB_PATH.exists()})
            elif action == "rag_search":
                send_msg({"ok": True, "results": query_rag(msg.get("query", ""))})
            elif action == "rag_write":
                send_msg({"ok": True, **write_rag_note(msg.get("tag", "memory"), msg.get("body", ""))})
            elif action == "rag_reindex":
                send_msg({"ok": True, **reindex_repos()})
            elif action == "mule_validate":
                send_msg({"ok": True, **validate_with_mule(msg.get("payload", "{}"))})
            elif action == "read_file":
                target = Path(msg.get("path", ""))
                if target.exists() and target.is_file():
                    send_msg({"ok": True, "path": str(target), "content": target.read_text(encoding="utf-8", errors="replace")[:16000]})
                else:
                    send_msg({"ok": False, "error": f"File not found: {target}"})
            else:
                send_msg({"ok": False, "error": f"Unknown action: {action}"})
        except Exception as exc:
            send_msg({"ok": False, "error": str(exc)})

if __name__ == "__main__":
    main()
