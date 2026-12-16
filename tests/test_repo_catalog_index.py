"""index_repo_catalog: adds missing repos, fills missing paths, never overwrites curated entries (temp home + temp DB)."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import subprocess
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db, rag2_write

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("index_rag2_topology", ROOT / "tools" / "index_rag2_topology.py")
IDX = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IDX)


def _repo(home: Path, name: str, *, rules: bool = False) -> Path:
    p = home / name
    p.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(p)], check=True)
    (p / "README.md").write_text(f"# {name} title\n", encoding="utf-8")
    if rules:
        (p / "FORGE_RULES.json").write_text("{}", encoding="utf-8")
    return p


def _entries(db: Path) -> dict:
    c = sqlite3.connect(str(db))
    try:
        return {r[0]: r for r in c.execute("SELECT id, title, when_to_use, payload_json FROM rag2_entries WHERE domain='repo_catalog'")}
    finally:
        c.close()


def test_registers_missing_repos_and_preserves_curated_entries(tmp_path):
    home, db = tmp_path / "home", tmp_path / "rag.sqlite"
    home.mkdir()
    ensure_rag2_db(db).close()
    _repo(home, "new-addon", rules=True)
    _repo(home, "ai-toolkit")
    _repo(home, "cascade-godot")
    _repo(home, "curated")
    (home / "not-a-repo").mkdir()
    (home / ".hidden").mkdir()
    rag2_write({"id": "repo_catalog:cascade-godot", "domain": "repo_catalog", "title": "Cascade (curated)",
                "when_to_use": "curated text", "payload": {"name": "cascade-godot", "local_path": None}}, db)
    rag2_write({"id": "repo_catalog:Curated", "domain": "repo_catalog", "title": "keep me",
                "when_to_use": "keep", "payload": {"local_path": "X:\\elsewhere"}}, db)

    res = IDX.index_repo_catalog(home, db)
    assert res["added"] == ["ai-toolkit", "new-addon"]
    assert res["path_filled"] == ["cascade-godot"]

    got = _entries(db)
    assert set(got) == {"repo_catalog:ai-toolkit", "repo_catalog:new-addon", "repo_catalog:cascade-godot", "repo_catalog:Curated"}
    new = json.loads(got["repo_catalog:new-addon"][3])
    assert new["has_forge_rules"] is True and new["kind"] == "local_repo" and Path(new["local_path"]) == home / "new-addon"
    assert "remote" not in json.dumps(new).lower() and "http" not in json.dumps(new).lower()
    assert json.loads(got["repo_catalog:ai-toolkit"][3])["kind"] == "third_party_clone"
    cg = got["repo_catalog:cascade-godot"]
    assert cg[1] == "Cascade (curated)" and cg[2] == "curated text" and Path(json.loads(cg[3])["local_path"]) == home / "cascade-godot"
    cur = got["repo_catalog:Curated"]  # case-insensitive match: neither re-added nor modified
    assert cur[1] == "keep me" and json.loads(cur[3])["local_path"] == "X:\\elsewhere"


def test_index_repo_catalog_is_idempotent(tmp_path):
    home, db = tmp_path / "home", tmp_path / "rag.sqlite"
    home.mkdir()
    ensure_rag2_db(db).close()
    _repo(home, "a")
    _repo(home, "b")
    assert IDX.index_repo_catalog(home, db)["added"] == ["a", "b"]
    again = IDX.index_repo_catalog(home, db)
    assert again == {"added": [], "path_filled": []}
    assert len(_entries(db)) == 2
