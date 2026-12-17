"""RAG 2: System, Models, Telemetry Bus, and Tool-Contract store.

Isolated from workbench_rag.sqlite / workspace_rag.db so infrastructure,
bus topology, and MCP tool-contract queries return zero domain-codex noise.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAG2_DB_PATH = REPO_ROOT / "data" / "system_topology_rag.sqlite"
RAG2_DOMAINS = (
    "pc_paths",
    "models_and_vram",
    "telemetry_bus",
    "mcp_tool_contracts",
    "client_configs",
    "review_staging",
    "distilled_patterns",
    "repo_catalog",
)


def ensure_rag2_db(db_path: Path = RAG2_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS rag2_entries (
            id TEXT PRIMARY KEY,
            domain TEXT NOT NULL,
            title TEXT NOT NULL,
            when_to_use TEXT NOT NULL DEFAULT '',
            do_not_use TEXT NOT NULL DEFAULT '',
            payload_json TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS ix_rag2_domain ON rag2_entries(domain)")
    conn.execute(
        """CREATE VIRTUAL TABLE IF NOT EXISTS rag2_fts USING fts5(
            id UNINDEXED,
            domain,
            title,
            when_to_use,
            do_not_use,
            payload_json
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS scrapyard (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            session_id TEXT NOT NULL,
            ai_family TEXT NOT NULL DEFAULT '',
            repo_path TEXT NOT NULL DEFAULT '',
            tool_name TEXT NOT NULL,
            full_args_json TEXT NOT NULL DEFAULT '{}',
            error_code TEXT NOT NULL DEFAULT '',
            error_detail TEXT NOT NULL DEFAULT '',
            diff_summary TEXT NOT NULL DEFAULT '',
            outcome TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'raw',
            slag_reason TEXT NOT NULL DEFAULT '',
            source_file TEXT NOT NULL DEFAULT ''
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS ix_scrapyard_session ON scrapyard(session_id, timestamp)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_scrapyard_status ON scrapyard(status)")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS bloom_steel (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL DEFAULT '',
            ai_family TEXT NOT NULL DEFAULT '',
            repo_path TEXT NOT NULL DEFAULT '',
            tool_name TEXT NOT NULL,
            error_code TEXT NOT NULL DEFAULT '',
            rejected_args_json TEXT NOT NULL DEFAULT '{}',
            error_detail TEXT NOT NULL DEFAULT '',
            chosen_args_json TEXT NOT NULL DEFAULT '{}',
            working_json_or_code TEXT NOT NULL DEFAULT '',
            root_cause_rule TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT 'scrapyard',
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS ix_bloom_status ON bloom_steel(status)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_bloom_tool ON bloom_steel(tool_name)")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS pure_steel (
            id TEXT PRIMARY KEY,
            bloom_id TEXT NOT NULL DEFAULT '',
            tool_name TEXT NOT NULL,
            error_code TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL,
            root_cause_rule TEXT NOT NULL,
            rejected_args_json TEXT NOT NULL DEFAULT '{}',
            chosen_args_json TEXT NOT NULL DEFAULT '{}',
            working_json_or_code TEXT NOT NULL DEFAULT '',
            sop_rule TEXT NOT NULL DEFAULT '',
            validator_stub_path TEXT NOT NULL DEFAULT '',
            promoted_at TEXT NOT NULL
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS ix_pure_tool ON pure_steel(tool_name)")
    conn.execute(
        """CREATE VIRTUAL TABLE IF NOT EXISTS rag_recipes_fts USING fts5(
            error_code,
            gate,
            rule_text,
            fix_formula,
            golden_packet_json
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS adapter_eval_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            evaluated_at TEXT NOT NULL,
            prod_adapter TEXT NOT NULL,
            cand_adapter TEXT NOT NULL,
            overall_pass_at_1 REAL NOT NULL,
            delta_vs_prod REAL NOT NULL,
            approved INTEGER NOT NULL,
            aabb_intersection_pass_at_1 REAL NOT NULL DEFAULT 1.0,
            aabb_intersection_miss_rate REAL NOT NULL DEFAULT 0.0,
            coplanar_z_fight_pass_at_1 REAL NOT NULL DEFAULT 1.0,
            coplanar_z_fight_miss_rate REAL NOT NULL DEFAULT 0.0,
            viewport_bounds_clip_pass_at_1 REAL NOT NULL DEFAULT 1.0,
            viewport_bounds_clip_miss_rate REAL NOT NULL DEFAULT 0.0,
            detached_hierarchy_pass_at_1 REAL NOT NULL DEFAULT 1.0,
            detached_hierarchy_miss_rate REAL NOT NULL DEFAULT 0.0
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS branch_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            session_id TEXT NOT NULL DEFAULT '',
            tool_branch TEXT NOT NULL,
            ai_family TEXT NOT NULL DEFAULT '',
            model_tier TEXT NOT NULL DEFAULT 'frontier',
            rung INTEGER NOT NULL DEFAULT 0,
            pass_at_1 REAL NOT NULL DEFAULT 1.0,
            retry_count INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            error_code TEXT NOT NULL DEFAULT '',
            gbnf_forced_token_rate REAL NOT NULL DEFAULT 0.0
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS gauntlet_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            tier TEXT NOT NULL,
            stage TEXT NOT NULL,
            pass_at_1 REAL NOT NULL DEFAULT 1.0,
            first_pass_mcaddon_yield REAL NOT NULL DEFAULT 0.0,
            gbnf_forced_token_rate REAL NOT NULL DEFAULT 0.0,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            error_code TEXT NOT NULL DEFAULT ''
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS release_stamps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            addon_name TEXT NOT NULL,
            addon_path TEXT NOT NULL,
            mcaddon_path TEXT NOT NULL DEFAULT '',
            mcaddon_sha256 TEXT NOT NULL,
            git_commit_sha TEXT NOT NULL DEFAULT '',
            battery_gate_fingerprint TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS ix_branch_tier ON branch_telemetry(tool_branch, model_tier)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_branch_err ON branch_telemetry(tool_branch, error_code)")
    # Schema migrations for existing DBs
    _ensure_columns(conn, "scrapyard", {
        "engine": "TEXT NOT NULL DEFAULT 'bedrock-forge-2'",
        "base_revision": "INTEGER NOT NULL DEFAULT 0",
        "scene_sha256": "TEXT NOT NULL DEFAULT ''",
        "model_fingerprint": "TEXT NOT NULL DEFAULT ''",
    })
    _ensure_columns(conn, "bloom_steel", {
        "ingot_type": "TEXT NOT NULL DEFAULT 'dpo_single'",
        "base_revision": "INTEGER NOT NULL DEFAULT 0",
        "scene_sha256": "TEXT NOT NULL DEFAULT ''",
        "model_fingerprint": "TEXT NOT NULL DEFAULT ''",
        "frequency_count": "INTEGER NOT NULL DEFAULT 1",
        "trajectory_steps_json": "TEXT NOT NULL DEFAULT '[]'",
        "replay_verified": "INTEGER NOT NULL DEFAULT 0",
        "ticket_status": "TEXT NOT NULL DEFAULT 'OPEN'",
        "builder_ai_family": "TEXT NOT NULL DEFAULT ''",
        "inspector_ai_family": "TEXT NOT NULL DEFAULT ''",
    })
    _ensure_columns(conn, "scrapyard", {
        "ticket_status": "TEXT NOT NULL DEFAULT 'OPEN'",
        "builder_ai_family": "TEXT NOT NULL DEFAULT ''",
        "inspector_ai_family": "TEXT NOT NULL DEFAULT ''",
    })
    _ensure_columns(conn, "branch_telemetry", {
        "gbnf_forced_token_rate": "REAL NOT NULL DEFAULT 0.0",
    })
    _ensure_columns(conn, "adapter_eval_telemetry", {
        "raw_mule_pass_rate": "REAL",  # share of structured completions MuleValidator accepts RAW (no think/fence stripping); NULL = not measured
        "canary_delta": "REAL",  # cand - prod canary_bench Pass@1; NULL = not measured (temper_schema gate: < -0.015 blocks)
        "gbnf_forced_token_rate": "REAL NOT NULL DEFAULT 0.0",
        "layer_scores_json": "TEXT NOT NULL DEFAULT '{}'",
        "eval_mode": "TEXT NOT NULL DEFAULT 'mock'",
        "json_parse_rate": "REAL NOT NULL DEFAULT -1.0",
        "defect_code_accuracy": "REAL NOT NULL DEFAULT -1.0",
        "entity_or_bone_accuracy": "REAL NOT NULL DEFAULT -1.0",
    })
    _ensure_columns(conn, "pure_steel", {
        "gate": "TEXT NOT NULL DEFAULT ''",
        "fix_formula": "TEXT NOT NULL DEFAULT ''",
        "golden_example_json": "TEXT NOT NULL DEFAULT '{}'",
        "frequency_count": "INTEGER NOT NULL DEFAULT 1",
    })
    _ensure_columns(conn, "branch_telemetry", {
        "gbnf_forced_token_rate": "REAL NOT NULL DEFAULT 0.0",
        # '' / 'llama_cpp_gbnf' = rate measured under a real grammar sampler; 'hf_estimate' = HF conformance estimate
        "forced_rate_source": "TEXT NOT NULL DEFAULT ''",
        # the model / GGUF / adapter that actually served the run ('' = legacy row written before this column existed)
        "model_name": "TEXT NOT NULL DEFAULT ''",
        # the GGUF / adapter file name that served it, and the first miss's one-line failure text (<=160 chars); '' on legacy rows
        "gguf": "TEXT NOT NULL DEFAULT ''",
        "fault_detail": "TEXT NOT NULL DEFAULT ''",
    })
    conn.commit()
    return conn


def _ensure_columns(conn: sqlite3.Connection, table: str, cols: dict[str, str]) -> None:
    existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for col, decl in cols.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def rag2_write(entry: dict, db_path: Path = RAG2_DB_PATH) -> dict:
    entry_id = str(entry.get("id") or "").strip()
    domain = str(entry.get("domain") or "").strip()
    title = str(entry.get("title") or "").strip()
    if not entry_id or not domain or not title:
        raise ValueError("id, domain, and title are required")
    if domain not in RAG2_DOMAINS:
        raise ValueError(f"domain must be one of {RAG2_DOMAINS}")

    when_to_use = str(entry.get("when_to_use") or "")
    do_not_use = str(entry.get("do_not_use") or "")
    payload = entry.get("payload") if "payload" in entry else entry.get("payload_json", {})
    if isinstance(payload, str):
        payload_json = payload
    else:
        payload_json = json.dumps(payload or {}, ensure_ascii=False)
    updated_at = str(entry.get("updated_at") or datetime.now(timezone.utc).isoformat())

    conn = ensure_rag2_db(db_path)
    try:
        conn.execute(
            """INSERT INTO rag2_entries (id, domain, title, when_to_use, do_not_use, payload_json, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 domain=excluded.domain,
                 title=excluded.title,
                 when_to_use=excluded.when_to_use,
                 do_not_use=excluded.do_not_use,
                 payload_json=excluded.payload_json,
                 updated_at=excluded.updated_at""",
            (entry_id, domain, title, when_to_use, do_not_use, payload_json, updated_at),
        )
        conn.execute("DELETE FROM rag2_fts WHERE id = ?", (entry_id,))
        conn.execute(
            """INSERT INTO rag2_fts (id, domain, title, when_to_use, do_not_use, payload_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (entry_id, domain, title, when_to_use, do_not_use, payload_json),
        )
        conn.commit()
    finally:
        conn.close()
    return {"ok": True, "id": entry_id, "domain": domain, "updated_at": updated_at}


def _fts_query(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", raw)
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:12])


def _row_to_dict(row) -> dict:
    try:
        payload = json.loads(row[5]) if row[5] else {}
    except Exception:
        payload = {"raw": row[5]}
    return {
        "id": row[0],
        "domain": row[1],
        "title": row[2],
        "when_to_use": row[3],
        "do_not_use": row[4],
        "payload": payload,
        "updated_at": row[6],
    }


def rag2_search(
    query: str = "",
    domain: str = "",
    limit: int = 12,
    db_path: Path = RAG2_DB_PATH,
) -> dict:
    limit = max(1, min(int(limit or 12), 100))
    domain = (domain or "").strip()
    query = (query or "").strip()
    conn = ensure_rag2_db(db_path)
    try:
        rows = []
        if query:
            fts_q = _fts_query(query)
            if fts_q:
                try:
                    sql = """
                        SELECT e.id, e.domain, e.title, e.when_to_use, e.do_not_use, e.payload_json, e.updated_at
                        FROM rag2_fts f
                        JOIN rag2_entries e ON e.id = f.id
                        WHERE rag2_fts MATCH ?
                    """
                    params: list = [fts_q]
                    if domain:
                        sql += " AND e.domain = ?"
                        params.append(domain)
                    sql += " ORDER BY bm25(rag2_fts) LIMIT ?"
                    params.append(limit)
                    rows = conn.execute(sql, params).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                like = f"%{query}%"
                sql = """
                    SELECT id, domain, title, when_to_use, do_not_use, payload_json, updated_at
                    FROM rag2_entries
                    WHERE (title LIKE ? OR when_to_use LIKE ? OR do_not_use LIKE ? OR payload_json LIKE ?)
                """
                params = [like, like, like, like]
                if domain:
                    sql += " AND domain = ?"
                    params.append(domain)
                sql += " ORDER BY updated_at DESC LIMIT ?"
                params.append(limit)
                rows = conn.execute(sql, params).fetchall()
        else:
            sql = "SELECT id, domain, title, when_to_use, do_not_use, payload_json, updated_at FROM rag2_entries"
            params = []
            if domain:
                sql += " WHERE domain = ?"
                params.append(domain)
            sql += " ORDER BY domain, id LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
        results = [_row_to_dict(r) for r in rows]
    finally:
        conn.close()
    return {"ok": True, "query": query, "domain": domain, "count": len(results), "results": results}


def rag2_manifest(db_path: Path = RAG2_DB_PATH) -> dict:
    conn = ensure_rag2_db(db_path)
    try:
        counts = {d: 0 for d in RAG2_DOMAINS}
        for dom, cnt in conn.execute("SELECT domain, COUNT(*) FROM rag2_entries GROUP BY domain").fetchall():
            counts[dom] = cnt
        total = sum(counts.values())
        last_indexed = conn.execute("SELECT MAX(updated_at) FROM rag2_entries").fetchone()[0]
    finally:
        conn.close()
    return {
        "ok": True,
        "db_path": str(db_path),
        "total": total,
        "domains": counts,
        "last_indexed": last_indexed,
    }


def sync_refinery_to_rag2_fts(db_path: Path = RAG2_DB_PATH, *, min_cluster_failures: int = 3) -> dict:
    """Sync pure_steel recipes and >=3-failure branch_telemetry clusters into main RAG 2 FTS5, and resolve matching review_staging items."""
    conn = ensure_rag2_db(db_path)
    synced_pure = 0
    synced_clusters = 0
    resolved_staging = 0
    try:
        pure_rows = conn.execute(
            "SELECT id, tool_name, error_code, title, root_cause_rule, sop_rule, gate, fix_formula, golden_example_json FROM pure_steel"
        ).fetchall()
        pure_by_key = {}
        for pid, tool, ecode, title, rule, sop_rule, gate, fix_f, golden in pure_rows:
            pure_by_key[(tool, ecode)] = pid
            rag2_write(
                {
                    "id": pid,
                    "domain": "distilled_patterns",
                    "title": title,
                    "when_to_use": f"Before calling {tool}: apply Pure Steel guard.",
                    "do_not_use": sop_rule or rule,
                    "payload": {
                        "status": "approved",
                        "tier": "pure_steel",
                        "tool_name": tool,
                        "error_code": ecode,
                        "gate": gate,
                        "fix_formula": fix_f,
                        "golden_example": golden,
                    },
                },
                db_path=db_path,
            )
            synced_pure += 1

        clusters = conn.execute(
            """SELECT tool_branch, error_code, COUNT(*) as cnt
               FROM branch_telemetry
               WHERE error_code != '' AND pass_at_1 < 1.0
               GROUP BY tool_branch, error_code
               HAVING cnt >= ?""",
            (int(min_cluster_failures),),
        ).fetchall()
        for branch, ecode, cnt in clusters:
            cid = f"branch_trap:{branch}:{ecode}"
            rag2_write(
                {
                    "id": cid,
                    "domain": "distilled_patterns",
                    "title": f"Branch Trap ({cnt}x): {branch} -> {ecode}",
                    "when_to_use": f"When calling {branch}; tighten schema clamps before execution.",
                    "do_not_use": f"Avoid {ecode} on {branch} ({cnt} recorded failures).",
                    "payload": {
                        "status": "approved",
                        "tier": "branch_cluster",
                        "tool_branch": branch,
                        "error_code": ecode,
                        "failures": int(cnt),
                    },
                },
                db_path=db_path,
            )
            synced_clusters += 1

        # Auto-link / resolve matching legacy review_staging items
        if pure_rows:
            staging = conn.execute(
                "SELECT id, title, do_not_use, payload_json FROM rag2_entries WHERE domain = 'review_staging'"
            ).fetchall()
            for sid, stitle, sdo, spayload in staging:
                try:
                    pdoc = json.loads(spayload) if spayload else {}
                except Exception:
                    pdoc = {}
                if pdoc.get("status") == "resolved_by_pure_steel":
                    continue
                scode = str(pdoc.get("code") or "")
                matched_pid = next(
                    (pid for (t, c), pid in pure_by_key.items() if (scode and scode == c) or (t and t in stitle)),
                    None,
                )
                if matched_pid:
                    pdoc["status"] = "resolved_by_pure_steel"
                    pdoc["resolved_by"] = matched_pid
                    conn.execute(
                        "UPDATE rag2_entries SET payload_json = ? WHERE id = ?",
                        (json.dumps(pdoc, ensure_ascii=False), sid),
                    )
                    resolved_staging += 1
            conn.commit()
    finally:
        conn.close()
    return {
        "ok": True,
        "synced_pure_steel": synced_pure,
        "synced_branch_clusters": synced_clusters,
        "resolved_review_staging": resolved_staging,
    }


def rag2_review_approve(entry_id: str, db_path: Path = RAG2_DB_PATH) -> dict:
    entry_id = (entry_id or "").strip()
    if not entry_id:
        raise ValueError("id is required")
    conn = ensure_rag2_db(db_path)
    try:
        row = conn.execute(
            "SELECT id, domain, title, when_to_use, do_not_use, payload_json FROM rag2_entries WHERE id = ?",
            (entry_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"entry not found: {entry_id}")
        try:
            payload = json.loads(row[5]) if row[5] else {}
        except Exception:
            payload = {"raw": row[5]}
        if not isinstance(payload, dict):
            payload = {"value": payload}
        payload["status"] = "approved"
        payload["promoted_from"] = row[1]
        new_id = entry_id.replace("review_staging:", "distilled_patterns:", 1) if entry_id.startswith("review_staging:") else f"distilled_patterns:{entry_id}"
        conn.execute("DELETE FROM rag2_entries WHERE id = ?", (entry_id,))
        conn.execute("DELETE FROM rag2_fts WHERE id = ?", (entry_id,))
        conn.commit()
    finally:
        conn.close()
    res = rag2_write(
        {
            "id": new_id,
            "domain": "distilled_patterns",
            "title": row[2],
            "when_to_use": row[3],
            "do_not_use": row[4],
            "payload": payload,
        },
        db_path=db_path,
    )
    return {"ok": True, "approved_id": new_id, "removed_staging_id": entry_id, "updated_at": res["updated_at"]}


def rag2_review_reject(entry_id: str, reason: str = "", db_path: Path = RAG2_DB_PATH) -> dict:
    entry_id = (entry_id or "").strip()
    if not entry_id:
        raise ValueError("id is required")
    conn = ensure_rag2_db(db_path)
    try:
        cur = conn.execute("DELETE FROM rag2_entries WHERE id = ?", (entry_id,))
        conn.execute("DELETE FROM rag2_fts WHERE id = ?", (entry_id,))
        conn.commit()
        deleted = cur.rowcount
    finally:
        conn.close()
    if deleted == 0:
        raise ValueError(f"entry not found: {entry_id}")
    return {"ok": True, "rejected_id": entry_id, "reason": reason}
