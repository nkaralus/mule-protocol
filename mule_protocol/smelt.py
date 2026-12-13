"""Tier 2 & 3 Forge Refinery: Scrapyard -> Bloom Steel Slag Cleaner -> Pure Steel.

Run as:
    python -m mule_protocol.smelt
    python -m mule_protocol.smelt --llm   # optional local Qwen/DeepSeek summarization (0 MB VRAM cleanup)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db, rag2_write  # noqa: E402

SYNTAX_ERROR_PATTERNS = (
    "SyntaxError",
    "IndentationError",
    "JSONDecodeError",
    "Expecting value",
    "Unterminated string",
    "unexpected EOF",
    "invalid syntax",
)


def default_scrapyard_dir() -> Path:
    return Path.home() / ".bedrock-forge-2" / "trajectories"


def default_usage_log_path() -> Path:
    return Path.home() / "logs" / "ai_usage.jsonl"


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_valid_json_text(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except Exception:
        return False


def _is_syntax_error(error_code: str, error_detail: str) -> bool:
    blob = f"{error_code} {error_detail}"
    return any(p.lower() in blob.lower() for p in SYNTAX_ERROR_PATTERNS)


def ingest_scrapyard(
    scrapyard_dir: Optional[Path] = None,
    db_path: Path = RAG2_DB_PATH,
) -> Dict[str, int]:
    """Ingest ~/.bedrock-forge-2/trajectories/scrapyard_*.jsonl into the scrapyard table."""
    sdir = Path(scrapyard_dir) if scrapyard_dir is not None else default_scrapyard_dir()
    conn = ensure_rag2_db(db_path)
    inserted = 0
    skipped = 0
    try:
        if sdir.is_dir():
            for path in sorted(sdir.glob("scrapyard_*.jsonl")):
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    continue
                for idx, line in enumerate(lines):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        # Record malformed JSON line as non-compiling slag
                        rid = _sha16(f"{path.name}:{idx}:{line[:120]}")
                        cur = conn.execute(
                            """INSERT OR IGNORE INTO scrapyard
                               (id, timestamp, session_id, ai_family, repo_path, tool_name,
                                full_args_json, error_code, error_detail, diff_summary,
                                outcome, status, slag_reason, source_file)
                               VALUES (?, ?, '', '', '', 'malformed_jsonl', ?, 'JSON_ERROR',
                                       'Non-compiling JSONL line', '', 'TRAP', 'slag', 'non_compiling_json', ?)""",
                            (rid, _now_iso(), line[:500], path.name),
                        )
                        inserted += cur.rowcount
                        continue
                    if not isinstance(rec, dict):
                        skipped += 1
                        continue
                    ts = str(rec.get("timestamp") or _now_iso())
                    sid = str(rec.get("session_id") or "")
                    fam = str(rec.get("ai_family") or "")
                    repo = str(rec.get("repo_path") or "")
                    tool = str(rec.get("tool_name") or "unknown")
                    raw_args = rec.get("full_args", {})
                    args_json = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, sort_keys=True, ensure_ascii=False)
                    ecode = str(rec.get("error_code") or "")
                    edetail = str(rec.get("error_detail") or "")
                    diff = str(rec.get("diff_summary") or "")
                    outcome = str(rec.get("outcome") or "PASS").upper()
                    if outcome not in ("PASS", "TRAP", "ROLLBACK"):
                        outcome = "TRAP"
                    rid = _sha16(f"{ts}|{sid}|{tool}|{outcome}|{args_json[:200]}|{idx}")
                    cur = conn.execute(
                        """INSERT OR IGNORE INTO scrapyard
                           (id, timestamp, session_id, ai_family, repo_path, tool_name,
                            full_args_json, error_code, error_detail, diff_summary,
                            outcome, status, slag_reason, source_file)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'raw', '', ?)""",
                        (rid, ts, sid, fam, repo, tool, args_json, ecode, edetail, diff, outcome, path.name),
                    )
                    if cur.rowcount:
                        inserted += 1
                    else:
                        skipped += 1
        conn.commit()
    finally:
        conn.close()
    return {"inserted": inserted, "skipped": skipped}


def clean_slag(conn: sqlite3.Connection) -> Dict[str, int]:
    """Mark duplicate retries, non-compiling JSON, and dead-end syntax errors as status='slag'."""
    rows = conn.execute(
        """SELECT id, session_id, tool_name, full_args_json, error_code, error_detail, outcome
           FROM scrapyard WHERE status = 'raw' ORDER BY session_id, timestamp, id"""
    ).fetchall()

    # Track which (session_id, tool_name) have any PASS so we know dead-ends
    pass_pairs = {
        (r[1], r[2]) for r in rows if r[6] == "PASS"
    }
    seen_sigs = set()
    counts = {"duplicate_retry": 0, "non_compiling_json": 0, "dead_end_syntax_error": 0}

    for rid, sid, tool, args_json, ecode, edetail, outcome in rows:
        reason = ""
        if not _is_valid_json_text(args_json):
            reason = "non_compiling_json"
        else:
            sig = (sid, tool, args_json, outcome, ecode)
            if sig in seen_sigs:
                reason = "duplicate_retry"
            else:
                seen_sigs.add(sig)
                if outcome in ("TRAP", "ROLLBACK") and _is_syntax_error(ecode, edetail) and (sid, tool) not in pass_pairs:
                    reason = "dead_end_syntax_error"
        if reason:
            conn.execute(
                "UPDATE scrapyard SET status = 'slag', slag_reason = ? WHERE id = ?",
                (reason, rid),
            )
            counts[reason] += 1
    conn.commit()
    return counts


def _summarize_rule_deterministic(tool: str, error_code: str, error_detail: str, rejected_args: str, chosen_args: str) -> str:
    detail = " ".join(error_detail.split())[:180]
    code_part = f" ({error_code})" if error_code else ""
    if detail:
        return f"Avoid {tool}{code_part} trap: {detail}"
    return f"Validate arguments for {tool}{code_part} before execution."


def summarize_with_local_llm(
    tool: str,
    error_code: str,
    error_detail: str,
    rejected_args: str,
    chosen_args: str,
    role: str = "router",
) -> str:
    """Optional local Qwen/DeepSeek summarization via llama.cpp with guaranteed 0 MB VRAM cleanup."""
    bf2_src = REPO_ROOT.parent / "bedrock-forge-2" / "src"
    if bf2_src.is_dir() and str(bf2_src) not in sys.path:
        sys.path.insert(0, str(bf2_src))
    try:
        from bedrock_forge_2 import harness, worker_manager
    except Exception:
        return _summarize_rule_deterministic(tool, error_code, error_detail, rejected_args, chosen_args)

    prompt = (
        "/no_think\nSummarize this failed->fixed tool recovery into ONE concise negative rule "
        "starting with 'NEVER ' (max 25 words).\n"
        f"Tool: {tool}\nError ({error_code}): {error_detail[:300]}\n"
        f"Rejected: {rejected_args[:300]}\nChosen: {chosen_args[:300]}"
    )
    try:
        def _call(url: str) -> str:
            body = {
                "messages": [{"role": "user", "content": harness.scrub(prompt)}],
                "temperature": 0,
                "max_tokens": 120,
            }
            out = harness.post_json(f"{url}/v1/chat/completions", body, timeout=120)
            return harness.strip_think(out["choices"][0]["message"]["content"]).strip()

        text = worker_manager.run_with_worker(role, _call)
        return text[:260] if text else _summarize_rule_deterministic(tool, error_code, error_detail, rejected_args, chosen_args)
    except Exception:
        return _summarize_rule_deterministic(tool, error_code, error_detail, rejected_args, chosen_args)
    finally:
        try:
            worker_manager.release_all()
        except Exception:
            pass


def extract_bloom_steel(
    conn: sqlite3.Connection,
    *,
    use_llm: bool = False,
    llm_fn: Optional[Callable[[str, str, str, str, str], str]] = None,
) -> int:
    """Link TRAP/ROLLBACK -> PASS sequences within the same session into bloom_steel recovery ingots."""
    rows = conn.execute(
        """SELECT id, timestamp, session_id, ai_family, repo_path, tool_name,
                  full_args_json, error_code, error_detail, diff_summary, outcome
           FROM scrapyard WHERE status = 'raw' ORDER BY session_id, timestamp, id"""
    ).fetchall()

    # Group by (session_id, tool_name)
    by_key: Dict[Tuple[str, str], List[Tuple[Any, ...]]] = {}
    for r in rows:
        by_key.setdefault((r[2], r[5]), []).append(r)

    created = 0
    for (sid, tool), seq in by_key.items():
        pending_fail = None
        for r in seq:
            rid, ts, _, fam, repo, _, args_json, ecode, edetail, diff, outcome = r
            if outcome in ("TRAP", "ROLLBACK"):
                pending_fail = r
            elif outcome == "PASS" and pending_fail is not None:
                f_id, _, _, _, _, _, f_args, f_code, f_detail, _, _ = pending_fail
                bid = f"bloom-{_sha16(f'{sid}|{tool}|{f_id}|{rid}')}"
                if llm_fn is not None:
                    rule = llm_fn(tool, f_code, f_detail, f_args, args_json)
                elif use_llm:
                    rule = summarize_with_local_llm(tool, f_code, f_detail, f_args, args_json)
                else:
                    rule = _summarize_rule_deterministic(tool, f_code, f_detail, f_args, args_json)
                working = diff or args_json
                cur = conn.execute(
                    """INSERT OR IGNORE INTO bloom_steel
                       (id, session_id, ai_family, repo_path, tool_name, error_code,
                        rejected_args_json, error_detail, chosen_args_json,
                        working_json_or_code, root_cause_rule, source, status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'scrapyard', 'pending', ?)""",
                    (bid, sid, fam, repo, tool, f_code, f_args, f_detail, args_json, working, rule, _now_iso()),
                )
                created += cur.rowcount
                conn.execute("UPDATE scrapyard SET status = 'bloomed' WHERE id IN (?, ?)", (f_id, rid))
                pending_fail = None
    conn.commit()
    return created


def backfill_existing_traps(
    conn: sqlite3.Connection,
    usage_log_path: Optional[Path] = None,
) -> Dict[str, int]:
    """Backfill existing review_staging cards and usage_log trap clusters into bloom_steel."""
    from_staging = 0
    from_usage = 0

    # 1. review_staging entries
    staging_rows = conn.execute(
        "SELECT id, title, when_to_use, do_not_use, payload_json FROM rag2_entries WHERE domain = 'review_staging'"
    ).fetchall()
    for rid, title, when_to_use, do_not_use, payload_json in staging_rows:
        try:
            payload = json.loads(payload_json) if payload_json else {}
        except json.JSONDecodeError:
            payload = {}
        bid = f"bloom-staging-{_sha16(rid)}"
        tool = str(payload.get("contract") or title)[:80]
        ecode = str(payload.get("code") or "STAGING_TRAP")
        rule = do_not_use or when_to_use or title
        cur = conn.execute(
            """INSERT OR IGNORE INTO bloom_steel
               (id, session_id, ai_family, repo_path, tool_name, error_code,
                rejected_args_json, error_detail, chosen_args_json,
                working_json_or_code, root_cause_rule, source, status, created_at)
               VALUES (?, 'backfill', 'mixed', '', ?, ?, '{}', ?, '{}', ?, ?, 'review_staging', 'pending', ?)""",
            (bid, tool, ecode, do_not_use or title, payload_json, rule, _now_iso()),
        )
        from_staging += cur.rowcount

    # 2. usage_log trap clusters
    upath = Path(usage_log_path) if usage_log_path is not None else default_usage_log_path()
    if upath.is_file():
        try:
            lines = upath.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        clusters: Counter[Tuple[str, str]] = Counter()
        samples: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not rec.get("ok"):
                key = (str(rec.get("tool") or "unknown"), str(rec.get("gate_code") or "ERR"))
                clusters[key] += 1
                samples[key] = rec
        for (tool, code), cnt in clusters.items():
            if cnt < 2:
                continue
            sample = samples[(tool, code)]
            bid = f"bloom-usage-{_sha16(f'{tool}|{code}')}"
            detail = str(sample.get("error_summary") or f"Repeated {code} ({cnt}x)")
            rule = _summarize_rule_deterministic(tool, code, detail, "{}", "{}")
            cur = conn.execute(
                """INSERT OR IGNORE INTO bloom_steel
                   (id, session_id, ai_family, repo_path, tool_name, error_code,
                    rejected_args_json, error_detail, chosen_args_json,
                    working_json_or_code, root_cause_rule, source, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, '{}', ?, '{}', '', ?, 'usage_log', 'pending', ?)""",
                (
                    bid,
                    str(sample.get("session_id") or "backfill"),
                    str(sample.get("ai_family") or ""),
                    str(sample.get("project") or ""),
                    tool,
                    code,
                    detail,
                    rule,
                    _now_iso(),
                ),
            )
            from_usage += cur.rowcount

    conn.commit()
    return {"review_staging": from_staging, "usage_log": from_usage}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48] or "ingot"


def promote_bloom_to_pure_steel(
    bloom_id: str,
    *,
    db_path: Path = RAG2_DB_PATH,
    sop_path: Optional[Path] = None,
    tests_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Promote an approved bloom_steel ingot to pure_steel, harden SOP.md, and generate a validator test stub."""
    conn = ensure_rag2_db(db_path)
    try:
        row = conn.execute(
            """SELECT id, tool_name, error_code, rejected_args_json, error_detail,
                      chosen_args_json, working_json_or_code, root_cause_rule
               FROM bloom_steel WHERE id = ?""",
            (bloom_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"bloom_steel ingot not found: {bloom_id}")
        bid, tool, ecode, rej_json, edetail, ch_json, working, rule = row
        pure_id = f"pure-{_sha16(bid)}"
        title = f"Pure Steel Guard: {tool} ({ecode or 'RULE'})"
        sop_rule = rule if rule.upper().startswith("- NEVER") else f"- NEVER {rule.lstrip('- ').strip()}"

        # 1. Append to SOP.md under ## 5. NEGATIVE RULES (idempotent)
        sop_updated = False
        if sop_path is not None and Path(sop_path).is_file():
            sp = Path(sop_path)
            content = sp.read_text(encoding="utf-8")
            if sop_rule not in content:
                marker = "## 6."
                if marker in content:
                    content = content.replace(marker, f"{sop_rule}\n\n{marker}", 1)
                else:
                    content = content.rstrip() + f"\n{sop_rule}\n"
                sp.write_text(content, encoding="utf-8", newline="\n")
                sop_updated = True

        # 2. Generate validator test stub
        stub_path_str = ""
        if tests_dir is not None:
            tdir = Path(tests_dir)
            tdir.mkdir(parents=True, exist_ok=True)
            stub_file = tdir / f"test_pure_steel_{_slug(tool)}_{pure_id[-6:]}.py"
            if not stub_file.exists():
                stub_code = (
                    f'"""Auto-generated Pure Steel validator stub for {tool} ({ecode})."""\n'
                    f"from __future__ import annotations\n\n"
                    f"PURE_STEEL_ID = {pure_id!r}\n"
                    f"TOOL_NAME = {tool!r}\n"
                    f"ERROR_CODE = {ecode!r}\n"
                    f"ROOT_CAUSE_RULE = {rule!r}\n\n\n"
                    f"def test_pure_steel_guard_metadata() -> None:\n"
                    f"    assert PURE_STEEL_ID.startswith('pure-')\n"
                    f"    assert TOOL_NAME\n"
                    f"    assert ROOT_CAUSE_RULE\n"
                )
                stub_file.write_text(stub_code, encoding="utf-8", newline="\n")
            stub_path_str = str(stub_file)

        now = _now_iso()
        conn.execute(
            """INSERT INTO pure_steel
               (id, bloom_id, tool_name, error_code, title, root_cause_rule,
                rejected_args_json, chosen_args_json, working_json_or_code,
                sop_rule, validator_stub_path, promoted_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 root_cause_rule=excluded.root_cause_rule,
                 sop_rule=excluded.sop_rule,
                 validator_stub_path=excluded.validator_stub_path,
                 promoted_at=excluded.promoted_at""",
            (pure_id, bid, tool, ecode, title, rule, rej_json, ch_json, working, sop_rule, stub_path_str, now),
        )
        conn.execute("UPDATE bloom_steel SET status = 'promoted' WHERE id = ?", (bid,))
        conn.commit()
    finally:
        conn.close()

    # Mirror into RAG 2 distilled_patterns (status=approved)
    rag2_write(
        {
            "id": pure_id,
            "domain": "distilled_patterns",
            "title": title,
            "when_to_use": f"Before calling {tool}: apply verified Pure Steel guard.",
            "do_not_use": sop_rule,
            "payload": {
                "status": "approved",
                "tier": "pure_steel",
                "bloom_id": bloom_id,
                "tool_name": tool,
                "error_code": ecode,
                "root_cause_rule": rule,
                "chosen_args": json.loads(ch_json) if _is_valid_json_text(ch_json) else {},
                "working_json_or_code": working,
            },
        },
        db_path=db_path,
    )
    return {
        "ok": True,
        "pure_id": pure_id,
        "bloom_id": bloom_id,
        "sop_updated": sop_updated,
        "validator_stub_path": stub_path_str,
    }


def export_datasets(
    db_path: Path = RAG2_DB_PATH,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export pure_steel (and promoted/pending bloom_steel) to pure_steel_sft.jsonl and pure_steel_dpo.jsonl."""
    odir = Path(out_dir) if out_dir is not None else (REPO_ROOT / "data")
    odir.mkdir(parents=True, exist_ok=True)
    sft_path = odir / "pure_steel_sft.jsonl"
    dpo_path = odir / "pure_steel_dpo.jsonl"

    conn = ensure_rag2_db(db_path)
    try:
        rows = conn.execute(
            """SELECT id, tool_name, error_code, title, root_cause_rule,
                      rejected_args_json, chosen_args_json, working_json_or_code
               FROM pure_steel ORDER BY promoted_at DESC"""
        ).fetchall()
    finally:
        conn.close()

    sft_lines: List[str] = []
    dpo_lines: List[str] = []
    for pid, tool, ecode, title, rule, rej_json, ch_json, working in rows:
        prompt = f"Execute {tool} safely without triggering {ecode or 'trap'}. Rule: {rule}"
        sft_rec = {
            "id": pid,
            "instruction": prompt,
            "input": rej_json,
            "output": working or ch_json,
            "tool_name": tool,
            "error_code": ecode,
        }
        dpo_rec = {
            "id": pid,
            "prompt": prompt,
            "chosen": ch_json or working,
            "rejected": rej_json,
            "tool_name": tool,
            "error_code": ecode,
        }
        sft_lines.append(json.dumps(sft_rec, ensure_ascii=False))
        dpo_lines.append(json.dumps(dpo_rec, ensure_ascii=False))

    sft_path.write_text("\n".join(sft_lines) + ("\n" if sft_lines else ""), encoding="utf-8", newline="\n")
    dpo_path.write_text("\n".join(dpo_lines) + ("\n" if dpo_lines else ""), encoding="utf-8", newline="\n")
    return {
        "ok": True,
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "sft_count": len(sft_lines),
        "dpo_count": len(dpo_lines),
    }


def refinery_summary(db_path: Path = RAG2_DB_PATH, limit: int = 25) -> Dict[str, Any]:
    """Return live Scrapyard -> Bloom Steel -> Pure Steel counts and recent ingots for the dashboard."""
    conn = ensure_rag2_db(db_path)
    try:
        sc_total = conn.execute("SELECT COUNT(*) FROM scrapyard").fetchone()[0]
        sc_slag = conn.execute("SELECT COUNT(*) FROM scrapyard WHERE status = 'slag'").fetchone()[0]
        sc_raw = conn.execute("SELECT COUNT(*) FROM scrapyard WHERE status = 'raw'").fetchone()[0]
        bl_total = conn.execute("SELECT COUNT(*) FROM bloom_steel").fetchone()[0]
        bl_pending = conn.execute("SELECT COUNT(*) FROM bloom_steel WHERE status = 'pending'").fetchone()[0]
        pu_total = conn.execute("SELECT COUNT(*) FROM pure_steel").fetchone()[0]

        blooms = [
            {
                "id": r[0], "session_id": r[1], "ai_family": r[2], "repo_path": r[3],
                "tool_name": r[4], "error_code": r[5], "rejected_args": r[6],
                "error_detail": r[7], "chosen_args": r[8], "working_json_or_code": r[9],
                "root_cause_rule": r[10], "source": r[11], "status": r[12], "created_at": r[13],
            }
            for r in conn.execute(
                """SELECT id, session_id, ai_family, repo_path, tool_name, error_code,
                          rejected_args_json, error_detail, chosen_args_json,
                          working_json_or_code, root_cause_rule, source, status, created_at
                   FROM bloom_steel WHERE status = 'pending' ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        ]
        pures = [
            {
                "id": r[0], "bloom_id": r[1], "tool_name": r[2], "error_code": r[3],
                "title": r[4], "root_cause_rule": r[5], "sop_rule": r[6],
                "validator_stub_path": r[7], "promoted_at": r[8],
            }
            for r in conn.execute(
                """SELECT id, bloom_id, tool_name, error_code, title, root_cause_rule,
                          sop_rule, validator_stub_path, promoted_at
                   FROM pure_steel ORDER BY promoted_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        ]
    finally:
        conn.close()
    return {
        "ok": True,
        "counts": {
            "scrapyard_total": sc_total,
            "scrapyard_raw": sc_raw,
            "scrapyard_slag": sc_slag,
            "bloom_total": bl_total,
            "bloom_pending": bl_pending,
            "pure_steel_total": pu_total,
        },
        "pending_bloom": blooms,
        "pure_steel": pures,
    }


def query_refinery(query: str = "", db_path: Path = RAG2_DB_PATH, limit: int = 5) -> Dict[str, Any]:
    """Query pure_steel ingots and active bloom_steel traps for MCP tool injection."""
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query or "") if len(t) >= 2]
    conn = ensure_rag2_db(db_path)
    try:
        pure_rows = conn.execute(
            """SELECT id, tool_name, error_code, title, root_cause_rule,
                      chosen_args_json, working_json_or_code, sop_rule
               FROM pure_steel ORDER BY promoted_at DESC LIMIT 50"""
        ).fetchall()
        bloom_rows = conn.execute(
            """SELECT id, tool_name, error_code, error_detail, root_cause_rule, chosen_args_json
               FROM bloom_steel WHERE status = 'pending' ORDER BY created_at DESC LIMIT 50"""
        ).fetchall()
    finally:
        conn.close()

    def _score(blob: str) -> int:
        if not tokens:
            return 1
        low = blob.lower()
        return sum(1 for t in tokens if t in low)

    pure_hits = []
    for r in pure_rows:
        blob = " ".join(str(x or "") for x in r)
        sc = _score(blob)
        if sc > 0:
            pure_hits.append((sc, {
                "id": r[0], "tool_name": r[1], "error_code": r[2], "title": r[3],
                "root_cause_rule": r[4], "chosen_args": r[5], "working_json_or_code": r[6],
                "sop_rule": r[7], "tier": "pure_steel",
            }))
    pure_hits.sort(key=lambda x: x[0], reverse=True)

    bloom_hits = []
    for r in bloom_rows:
        blob = " ".join(str(x or "") for x in r)
        sc = _score(blob)
        if sc > 0:
            bloom_hits.append((sc, {
                "id": r[0], "tool_name": r[1], "error_code": r[2], "error_detail": r[3],
                "root_cause_rule": r[4], "chosen_args": r[5], "tier": "bloom_steel",
            }))
    bloom_hits.sort(key=lambda x: x[0], reverse=True)

    return {
        "ok": True,
        "pure_steel": [x[1] for x in pure_hits[:limit]],
        "bloom_traps": [x[1] for x in bloom_hits[:limit]],
    }


def smelt_all(
    *,
    scrapyard_dir: Optional[Path] = None,
    usage_log_path: Optional[Path] = None,
    db_path: Path = RAG2_DB_PATH,
    use_llm: bool = False,
    llm_fn: Optional[Callable[[str, str, str, str, str], str]] = None,
) -> Dict[str, Any]:
    """Run the full Tier 2 smelt pipeline: ingest -> clean slag -> extract bloom -> backfill."""
    ingested = ingest_scrapyard(scrapyard_dir=scrapyard_dir, db_path=db_path)
    conn = ensure_rag2_db(db_path)
    try:
        slag = clean_slag(conn)
        bloomed = extract_bloom_steel(conn, use_llm=use_llm, llm_fn=llm_fn)
        backfilled = backfill_existing_traps(conn, usage_log_path=usage_log_path)
    finally:
        conn.close()
    summary = refinery_summary(db_path=db_path)
    return {
        "ok": True,
        "ingested": ingested,
        "slag": slag,
        "bloom_extracted": bloomed,
        "backfilled": backfilled,
        "counts": summary["counts"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Forge Refinery Tier 2 Smelter (Scrapyard -> Bloom Steel).")
    parser.add_argument("--scrapyard-dir", default="", help="Override scrapyard trajectories directory.")
    parser.add_argument("--usage-log", default="", help="Override ai_usage.jsonl path.")
    parser.add_argument("--db", default="", help="Override system_topology_rag.sqlite path.")
    parser.add_argument("--llm", action="store_true", help="Use local Qwen/DeepSeek via llama.cpp (0 MB VRAM cleanup).")
    parser.add_argument("--export", action="store_true", help="Also export pure_steel SFT/DPO JSONL datasets.")
    args = parser.parse_args(argv)

    db_path = Path(args.db) if args.db else RAG2_DB_PATH
    res = smelt_all(
        scrapyard_dir=Path(args.scrapyard_dir) if args.scrapyard_dir else None,
        usage_log_path=Path(args.usage_log) if args.usage_log else None,
        db_path=db_path,
        use_llm=args.llm,
    )
    if args.export:
        res["export"] = export_datasets(db_path=db_path)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
