import sqlite3
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "rag" / "workspace_rag.db"

WATCH_ROOTS = [
    Path(r"C:\Users\Nkara\mule-protocol"),
    Path(r"C:\Users\Nkara\bedrock-settlement-runtime"),
    Path(r"C:\Users\Nkara\Gemini-tools-and-understanding"),
    Path(r"C:\Users\Nkara\bedrock-forge-mcp"),
    Path(r"C:\Users\Nkara\bedrock_settlement_runtimev2"),
    Path(r"C:\Users\Nkara\java-forge-mcp"),
    Path(r"C:\Users\Nkara\air-ship-java"),
]

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".pytest_cache", "dist", "build", ".gradle", ".idea"}
ALLOWED_EXTS = {".py", ".md", ".json", ".toml", ".yaml", ".yml", ".js", ".ts", ".html", ".css", ".ps1", ".sh", ".mcfunction", ".java", ".cs"}

def index_all():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DROP TABLE IF EXISTS docs")
    conn.execute("CREATE VIRTUAL TABLE docs USING fts5(repo, path, content, updated_at)")
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS notes USING fts5(tag, body, created_at)")

    now = datetime.now(timezone.utc).isoformat()
    count = 0
    for root in WATCH_ROOTS:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTS and p.stat().st_size <= 250_000:
                text = p.read_text(encoding="utf-8", errors="replace")
                rel = str(p.relative_to(root))
                conn.execute("INSERT INTO docs(repo, path, content, updated_at) VALUES (?, ?, ?, ?)", (root.name, rel, text, now))
                count += 1
    conn.commit()
    conn.close()
    print(f"Indexed {count} files into {DB_PATH}")

if __name__ == "__main__":
    index_all()
