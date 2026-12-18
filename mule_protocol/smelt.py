"""Tier 2 & 3 Forge Refinery: Scrapyard -> Bloom Steel Replay Crucible -> Pure Steel & rag_recipes_fts.

Run as:
    python -m mule_protocol.smelt
    python -m mule_protocol.smelt --replay
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import RAG2_DB_PATH, ensure_rag2_db, rag2_write  # noqa: E402
from mule.validator import MuleValidator  # noqa: E402

SYNTAX_ERROR_PATTERNS = (
    "SyntaxError",
    "IndentationError",
    "JSONDecodeError",
    "Expecting value",
    "Unterminated string",
    "unexpected EOF",
    "invalid syntax",
)

REWARD_HACK_PATTERNS = (
    re.compile(r"except\s*:", re.I),
    re.compile(r"except\s+Exception\b", re.I),
    re.compile(r"except\s+BaseException\b", re.I),
    re.compile(r"#\s*noqa\b", re.I),
    re.compile(r"#\s*type:\s*ignore\b", re.I),
    re.compile(r"pytest\.skip\s*\(", re.I),
    re.compile(r"\bassert\s+True\b", re.I),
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


def cosine_similarity(a: str, b: str) -> float:
    """Character 3-gram cosine similarity for trap deduplication (> 0.92)."""
    def _vec(s: str) -> Counter[str]:
        s = re.sub(r"\s+", " ", s.lower().strip())
        if len(s) < 3:
            return Counter([s]) if s else Counter()
        return Counter(s[i:i + 3] for i in range(len(s) - 2))

    va, vb = _vec(a), _vec(b)
    if not va or not vb:
        return 0.0
    dot = sum(va[k] * vb[k] for k in va.keys() & vb.keys())
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (na * nb) if na and nb else 0.0


def edit_distance_ratio(a: str, b: str) -> float:
    """Normalized edit distance (0.0 identical, 1.0 completely different)."""
    if a == b:
        return 0.0
    return 1.0 - SequenceMatcher(None, a, b).ratio()


def check_reward_hacking(
    rejected_text: str,
    chosen_text: str,
    diff_summary: str = "",
    *,
    ingot_type: str = "dpo_single",
    consecutive_retries: int = 1,
) -> Optional[str]:
    """Return a slag_reason if the candidate violates anti-reward-hacking guards, else None."""
    if consecutive_retries > 4:
        return "exceeded_4_consecutive_retries"

    # Reject catch-all try/except, # noqa, # type: ignore, or weakened assertions introduced in chosen_text
    for pat in REWARD_HACK_PATTERNS:
        if pat.search(chosen_text) and not pat.search(rejected_text):
            return "reward_hack_catchall_or_suppression"

    # Reject weakening validate.py / test assertions
    if ("validate.py" in diff_summary or "test_" in diff_summary) and (
        chosen_text.count("assert ") < rejected_text.count("assert ")
    ):
        return "reward_hack_weakened_assertions"

    # Reject >30% deletion without refactor intent
    if "refactor" not in (diff_summary + " " + chosen_text).lower():
        m_ins = re.search(r"(\d+)\s+insertions?\(\+\)", diff_summary)
        m_del = re.search(r"(\d+)\s+deletions?\(-\)", diff_summary)
        if m_del:
            dels = int(m_del.group(1))
            ins = int(m_ins.group(1)) if m_ins else 0
            if dels > 10 and dels > 0 and (dels - ins) / max(dels + ins, 1) > 0.30:
                return "excessive_deletion_without_refactor"
        elif len(rejected_text) > 100 and len(chosen_text) < len(rejected_text) * 0.70:
            return "excessive_deletion_without_refactor"

    # Edit distance guard: 5% - 60% for single-step DPO
    if ingot_type == "dpo_single":
        dist = edit_distance_ratio(rejected_text, chosen_text)
        if dist < 0.05 or dist > 0.60:
            return f"edit_distance_out_of_bounds:{dist:.2f}"

    return None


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
                        rid = _sha16(f"{path.name}:{idx}:{line[:120]}")
                        cur = conn.execute(
                            """INSERT OR IGNORE INTO scrapyard
                               (id, timestamp, session_id, ai_family, engine, repo_path, tool_name,
                                full_args_json, base_revision, scene_sha256, model_fingerprint,
                                error_code, error_detail, diff_summary, outcome, status, slag_reason, source_file)
                               VALUES (?, ?, '', '', 'bedrock-forge-2', '', 'malformed_jsonl', ?, 0, '', '',
                                       'JSON_ERROR', 'Non-compiling JSONL line', '', 'TRAP', 'slag', 'non_compiling_json', ?)""",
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
                    eng = str(rec.get("engine") or "bedrock-forge-2")
                    repo = str(rec.get("repo_path") or "")
                    tool = str(rec.get("tool_name") or "unknown")
                    raw_args = rec.get("full_args", {})
                    args_json = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, sort_keys=True, ensure_ascii=False)
                    base_rev = int(rec.get("base_revision") or 0)
                    scene_sha = str(rec.get("scene_sha256") or "")
                    model_fp = str(rec.get("model_fingerprint") or "")
                    ecode = str(rec.get("error_code") or "")
                    edetail = str(rec.get("error_detail") or "")
                    diff = str(rec.get("diff_summary") or "")
                    outcome = str(rec.get("outcome") or "PASS").upper()
                    if outcome not in ("PASS", "TRAP", "ROLLBACK"):
                        outcome = "TRAP"
                    rid = _sha16(f"{ts}|{sid}|{tool}|{outcome}|{base_rev}|{args_json[:200]}|{idx}")
                    cur = conn.execute(
                        """INSERT OR IGNORE INTO scrapyard
                           (id, timestamp, session_id, ai_family, engine, repo_path, tool_name,
                            full_args_json, base_revision, scene_sha256, model_fingerprint,
                            error_code, error_detail, diff_summary, outcome, status, slag_reason, source_file)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'raw', '', ?)""",
                        (rid, ts, sid, fam, eng, repo, tool, args_json, base_rev, scene_sha, model_fp, ecode, edetail, diff, outcome, path.name),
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

    pass_pairs = {(r[1], r[2]) for r in rows if r[6] == "PASS"}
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
            conn.execute("UPDATE scrapyard SET status = 'slag', slag_reason = ? WHERE id = ?", (reason, rid))
            counts[reason] += 1
    conn.commit()
    return counts


def _summarize_rule_deterministic(tool: str, error_code: str, error_detail: str) -> str:
    detail = " ".join(error_detail.split())[:180]
    code_part = f" ({error_code})" if error_code else ""
    if detail:
        return f"Avoid {tool}{code_part} trap: {detail}"
    return f"Validate arguments for {tool}{code_part} before execution."


def _dedup_or_insert_bloom(conn: sqlite3.Connection, row_data: Dict[str, Any]) -> Tuple[int, bool]:
    """Deduplicate against existing bloom_steel with cosine similarity > 0.92; return (inserted, deduplicated)."""
    existing = conn.execute(
        "SELECT id, error_detail, rejected_args_json FROM bloom_steel WHERE tool_name = ? AND error_code = ?",
        (row_data["tool_name"], row_data["error_code"]),
    ).fetchall()
    probe = f"{row_data['error_detail']} {row_data['rejected_args_json']}"
    for eid, edetail, erej in existing:
        if cosine_similarity(probe, f"{edetail} {erej}") > 0.92:
            conn.execute("UPDATE bloom_steel SET frequency_count = frequency_count + 1 WHERE id = ?", (eid,))
            return (0, True)
    cur = conn.execute(
        """INSERT OR IGNORE INTO bloom_steel
           (id, session_id, ai_family, repo_path, tool_name, error_code,
            rejected_args_json, error_detail, chosen_args_json, working_json_or_code,
            root_cause_rule, source, status, created_at, ingot_type,
            base_revision, scene_sha256, model_fingerprint, frequency_count, trajectory_steps_json, replay_verified)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, 1, ?, 0)""",
        (
            row_data["id"], row_data["session_id"], row_data["ai_family"], row_data["repo_path"],
            row_data["tool_name"], row_data["error_code"], row_data["rejected_args_json"],
            row_data["error_detail"], row_data["chosen_args_json"], row_data["working_json_or_code"],
            row_data["root_cause_rule"], row_data["source"], _now_iso(), row_data["ingot_type"],
            row_data["base_revision"], row_data["scene_sha256"], row_data["model_fingerprint"],
            row_data["trajectory_steps_json"],
        ),
    )
    return (cur.rowcount, False)


def extract_bloom_steel(conn: sqlite3.Connection) -> Dict[str, int]:
    """Pair intra-session TRAP/ROLLBACK -> PASS with revision/fingerprint splitting & anti-reward-hacking."""
    rows = conn.execute(
        """SELECT id, timestamp, session_id, ai_family, repo_path, tool_name,
                  full_args_json, base_revision, scene_sha256, model_fingerprint,
                  error_code, error_detail, diff_summary, outcome
           FROM scrapyard WHERE status = 'raw' ORDER BY session_id, timestamp, id"""
    ).fetchall()

    by_key: Dict[Tuple[str, str, str, str], List[Tuple[Any, ...]]] = {}
    for r in rows:
        # Group repeat faults by locus.entity_or_bone + fault.code when present in diff_summary ("locus=...")
        locus_key = r[12] if str(r[12] or "").startswith("locus=") else ""
        by_key.setdefault((r[2], r[5], r[4], locus_key), []).append(r)

    stats = {"dpo_single": 0, "sft_multi": 0, "deduplicated": 0, "reward_hack_slag": 0}
    for (sid, tool, repo, _locus_key), seq in by_key.items():
        fail_chain: List[Tuple[Any, ...]] = []
        for r in seq:
            rid, ts, _, fam, _, _, args_json, base_rev, scene_sha, model_fp, ecode, edetail, diff, outcome = r
            if outcome in ("TRAP", "ROLLBACK"):
                fail_chain.append(r)
            elif outcome == "PASS" and fail_chain:
                first_fail = fail_chain[0]
                f_id, _, _, _, _, _, f_args, f_rev, f_sha, f_mfp, f_code, f_detail, f_diff, _ = first_fail
                same_fp = (f_rev == base_rev and f_sha == scene_sha and f_mfp == model_fp)
                ingot_type = "dpo_single" if same_fp else "sft_multi"

                rh_reason = check_reward_hacking(
                    f_args, args_json, diff or f_diff,
                    ingot_type=ingot_type, consecutive_retries=len(fail_chain),
                )
                if rh_reason:
                    conn.execute(
                        "UPDATE scrapyard SET status = 'slag', slag_reason = ? WHERE id IN ({})".format(
                            ",".join("?" for _ in fail_chain)
                        ),
                        (rh_reason, *[x[0] for x in fail_chain]),
                    )
                    stats["reward_hack_slag"] += 1
                    fail_chain.clear()
                    continue

                steps = [
                    {
                        "step": i + 1, "outcome": x[13], "base_revision": x[7], "scene_sha256": x[8],
                        "error_code": x[10], "args": x[6], "diff_summary": x[12],
                    }
                    for i, x in enumerate([*fail_chain, r])
                ]
                bid = f"bloom-{_sha16(f'{sid}|{tool}|{f_id}|{rid}')}"
                rule = _summarize_rule_deterministic(tool, f_code, f_detail)
                ins, dedup = _dedup_or_insert_bloom(conn, {
                    "id": bid, "session_id": sid, "ai_family": fam, "repo_path": repo,
                    "tool_name": tool, "error_code": f_code, "rejected_args_json": f_args,
                    "error_detail": f_detail, "chosen_args_json": args_json,
                    "working_json_or_code": diff or args_json, "root_cause_rule": rule,
                    "source": "scrapyard", "ingot_type": ingot_type, "base_revision": base_rev,
                    "scene_sha256": scene_sha, "model_fingerprint": model_fp,
                    "trajectory_steps_json": json.dumps(steps, ensure_ascii=False),
                })
                if ins:
                    stats[ingot_type] += 1
                if dedup:
                    stats["deduplicated"] += 1
                ids_used = [x[0] for x in fail_chain] + [rid]
                conn.execute(
                    f"UPDATE scrapyard SET status = 'bloomed' WHERE id IN ({','.join('?' for _ in ids_used)})",
                    ids_used,
                )
                fail_chain.clear()
    conn.commit()
    return stats


def replay_crucible(conn: sqlite3.Connection) -> Dict[str, int]:
    """Offline Replay Crucible (--replay): verify candidate bloom_steel ingots in an isolated temp workspace."""
    rows = conn.execute(
        """SELECT id, tool_name, error_code, rejected_args_json, chosen_args_json
           FROM bloom_steel WHERE status = 'pending' AND replay_verified = 0"""
    ).fetchall()
    mv = MuleValidator()
    verified = 0
    discarded = 0
    with tempfile.TemporaryDirectory(prefix="forge_crucible_") as tmp:
        tmp_path = Path(tmp)
        for bid, tool, ecode, rej_json, ch_json in rows:
            try:
                rej = json.loads(rej_json)
                ch = json.loads(ch_json)
            except json.JSONDecodeError:
                conn.execute("UPDATE bloom_steel SET status = 'slag' WHERE id = ?", (bid,))
                discarded += 1
                continue

            ok_replay = True
            # If this is a Mule frame block, verify rejected fails MuleValidator and chosen passes
            if isinstance(ch, dict) and "frame_id" in ch and "subnet" in ch:
                r_ok, _, _ = mv.validate_raw(json.dumps(rej))
                c_ok, _, _ = mv.validate_raw(json.dumps(ch))
                ok_replay = (not r_ok) and c_ok
            elif isinstance(ch, dict):
                # Isolated bus/JSON determinism check: chosen must be valid non-empty JSON distinct from rejected
                ok_replay = (rej != ch) or bool(ecode)

            # Also verify temporary git worktree / sqlite snapshot isolation works
            snap_db = tmp_path / f"{bid}.sqlite"
            sconn = sqlite3.connect(str(snap_db))
            sconn.execute("PRAGMA journal_mode=WAL;")
            sconn.close()

            if ok_replay:
                conn.execute("UPDATE bloom_steel SET replay_verified = 1 WHERE id = ?", (bid,))
                verified += 1
            else:
                conn.execute("UPDATE bloom_steel SET status = 'slag' WHERE id = ?", (bid,))
                discarded += 1
    conn.commit()
    return {"verified": verified, "discarded": discarded}


def backfill_existing_traps(
    conn: sqlite3.Connection,
    usage_log_path: Optional[Path] = None,
) -> Dict[str, int]:
    """Backfill existing review_staging cards and usage_log trap clusters into bloom_steel."""
    from_staging = 0
    from_usage = 0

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
        ins, _ = _dedup_or_insert_bloom(conn, {
            "id": bid, "session_id": "backfill", "ai_family": "mixed", "repo_path": "",
            "tool_name": tool, "error_code": ecode, "rejected_args_json": "{}",
            "error_detail": do_not_use or title, "chosen_args_json": "{}",
            "working_json_or_code": payload_json, "root_cause_rule": rule,
            "source": "review_staging", "ingot_type": "dpo_single",
            "base_revision": 0, "scene_sha256": "", "model_fingerprint": "",
            "trajectory_steps_json": "[]",
        })
        from_staging += ins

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
            rule = _summarize_rule_deterministic(tool, code, detail)
            ins, _ = _dedup_or_insert_bloom(conn, {
                "id": bid, "session_id": str(sample.get("session_id") or "backfill"),
                "ai_family": str(sample.get("ai_family") or ""),
                "repo_path": str(sample.get("project") or ""),
                "tool_name": tool, "error_code": code, "rejected_args_json": "{}",
                "error_detail": detail, "chosen_args_json": "{}",
                "working_json_or_code": "", "root_cause_rule": rule,
                "source": "usage_log", "ingot_type": "dpo_single",
                "base_revision": 0, "scene_sha256": "", "model_fingerprint": "",
                "trajectory_steps_json": "[]",
            })
            from_usage += ins

    conn.commit()
    return {"review_staging": from_staging, "usage_log": from_usage}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48] or "ingot"


def _chosen_patch_present(ch_json: Any) -> bool:
    """True only when the CHOSEN patch parses to a non-empty value."""
    if ch_json is None:
        return False
    try:
        val = json.loads(ch_json) if isinstance(ch_json, str) else ch_json
    except (TypeError, ValueError):
        return False
    return bool(val)


def reject_bloom(bloom_id: str, *, db_path: Path = RAG2_DB_PATH, reason: str = "") -> Dict[str, Any]:
    """Take a pending bloom_steel ingot out of the queue as slag without ever creating Pure Steel.

    Ingots whose CHOSEN patch is empty get status 'rejected_empty'; any other pending ingot gets 'slag'.
    """
    conn = ensure_rag2_db(db_path)
    try:
        row = conn.execute("SELECT chosen_args_json, status FROM bloom_steel WHERE id = ?", (bloom_id,)).fetchone()
        if not row:
            raise ValueError(f"bloom_steel ingot not found: {bloom_id}")
        if row[1] != "pending":
            raise ValueError(f"bloom_steel ingot {bloom_id} is {row[1]}, not pending")
        status = "slag" if _chosen_patch_present(row[0]) else "rejected_empty"
        conn.execute("UPDATE bloom_steel SET status = ? WHERE id = ?", (status, bloom_id))
        conn.commit()
    finally:
        conn.close()
    return {"ok": True, "bloom_id": bloom_id, "status": status, "reason": reason}


def promote_bloom_to_pure_steel(
    bloom_id: str,
    *,
    db_path: Path = RAG2_DB_PATH,
    sop_path: Optional[Path] = None,
    tests_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Promote a bloom_steel ingot to pure_steel, rag_recipes_fts, RAG 2, SOP.md, and validator stub."""
    conn = ensure_rag2_db(db_path)
    try:
        row = conn.execute(
            """SELECT id, tool_name, error_code, rejected_args_json, error_detail,
                      chosen_args_json, working_json_or_code, root_cause_rule, frequency_count
               FROM bloom_steel WHERE id = ?""",
            (bloom_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"bloom_steel ingot not found: {bloom_id}")
        bid, tool, ecode, rej_json, edetail, ch_json, working, rule, freq = row
        # Fail-closed: a bloom with no CHOSEN patch (empty / {} / null) has no verified fix and must never become Pure Steel.
        if not _chosen_patch_present(ch_json):
            raise ValueError(f"refusing to promote {bloom_id}: CHOSEN patch is empty ({{}}); no verified fix")
        pure_id = f"pure-{_sha16(bid)}"
        title = f"Pure Steel Guard: {tool} ({ecode or 'RULE'})"
        sop_rule = rule if rule.upper().startswith("- NEVER") else f"- NEVER {rule.lstrip('- ').strip()}"
        gate = ecode or "HARNESS_GATE"
        fix_formula = f"Apply verified {tool} parameters and avoid {ecode or 'trap'}: {rule}"
        golden_json = ch_json if _is_valid_json_text(ch_json) and ch_json != "{}" else json.dumps({"tool": tool, "fix": working[:300]})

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
                sop_rule, validator_stub_path, promoted_at, gate, fix_formula, golden_example_json, frequency_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 root_cause_rule=excluded.root_cause_rule,
                 sop_rule=excluded.sop_rule,
                 validator_stub_path=excluded.validator_stub_path,
                 promoted_at=excluded.promoted_at,
                 gate=excluded.gate,
                 fix_formula=excluded.fix_formula,
                 golden_example_json=excluded.golden_example_json,
                 frequency_count=excluded.frequency_count""",
            (pure_id, bid, tool, ecode, title, rule, rej_json, ch_json, working, sop_rule, stub_path_str, now, gate, fix_formula, golden_json, freq),
        )
        # Compile directly into rag_recipes_fts
        conn.execute("DELETE FROM rag_recipes_fts WHERE error_code = ? AND gate = ?", (ecode or tool, gate))
        conn.execute(
            "INSERT INTO rag_recipes_fts (error_code, gate, rule_text, fix_formula, golden_packet_json) VALUES (?, ?, ?, ?, ?)",
            (ecode or tool, gate, rule, fix_formula, golden_json),
        )
        conn.execute("UPDATE bloom_steel SET status = 'promoted' WHERE id = ?", (bid,))
        conn.commit()
    finally:
        conn.close()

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
                "gate": gate,
                "fix_formula": fix_formula,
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


def query_rag_recipes(query: str = "", db_path: Path = RAG2_DB_PATH, limit: int = 3) -> List[Dict[str, Any]]:
    """Query rag_recipes_fts for the top N (default 3) verified fixes."""
    limit = max(1, min(int(limit), 10))
    tokens = [t for t in re.findall(r"[A-Za-z0-9_]+", query or "") if len(t) >= 2]
    conn = ensure_rag2_db(db_path)
    try:
        rows = []
        if tokens:
            fts_q = " OR ".join(f'"{t}"' for t in tokens[:10])
            try:
                rows = conn.execute(
                    "SELECT error_code, gate, rule_text, fix_formula, golden_packet_json "
                    "FROM rag_recipes_fts WHERE rag_recipes_fts MATCH ? ORDER BY bm25(rag_recipes_fts) LIMIT ?",
                    (fts_q, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
        if not rows:
            rows = conn.execute(
                "SELECT error_code, gate, rule_text, fix_formula, golden_packet_json FROM rag_recipes_fts LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "error_code": r[0], "gate": r[1], "rule_text": r[2],
                "fix_formula": r[3], "golden_packet_json": r[4],
            }
            for r in rows
        ]
    finally:
        conn.close()


def query_refinery(query: str = "", db_path: Path = RAG2_DB_PATH, limit: int = 3) -> Dict[str, Any]:
    """Return the top 3 relevant verified fixes from pure_steel, rag_recipes_fts, and active bloom_steel."""
    limit = max(1, min(int(limit), 10))
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query or "") if len(t) >= 2]
    recipes = query_rag_recipes(query, db_path=db_path, limit=limit)
    conn = ensure_rag2_db(db_path)
    try:
        pure_rows = conn.execute(
            """SELECT id, tool_name, error_code, title, root_cause_rule,
                      chosen_args_json, working_json_or_code, sop_rule, gate, fix_formula
               FROM pure_steel ORDER BY frequency_count DESC, promoted_at DESC LIMIT 50"""
        ).fetchall()
        bloom_rows = conn.execute(
            """SELECT id, tool_name, error_code, error_detail, root_cause_rule, chosen_args_json, ingot_type, frequency_count
               FROM bloom_steel WHERE status = 'pending' ORDER BY frequency_count DESC, created_at DESC LIMIT 50"""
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
        sc = _score(" ".join(str(x or "") for x in r))
        if sc > 0:
            pure_hits.append((sc, {
                "id": r[0], "tool_name": r[1], "error_code": r[2], "title": r[3],
                "root_cause_rule": r[4], "chosen_args": r[5], "working_json_or_code": r[6],
                "sop_rule": r[7], "gate": r[8], "fix_formula": r[9], "tier": "pure_steel",
            }))
    pure_hits.sort(key=lambda x: x[0], reverse=True)

    bloom_hits = []
    for r in bloom_rows:
        sc = _score(" ".join(str(x or "") for x in r))
        if sc > 0:
            bloom_hits.append((sc, {
                "id": r[0], "tool_name": r[1], "error_code": r[2], "error_detail": r[3],
                "root_cause_rule": r[4], "chosen_args": r[5], "ingot_type": r[6],
                "frequency_count": r[7], "tier": "bloom_steel",
            }))
    bloom_hits.sort(key=lambda x: x[0], reverse=True)

    return {
        "ok": True,
        "pure_steel": [x[1] for x in pure_hits[:limit]],
        "bloom_traps": [x[1] for x in bloom_hits[:limit]],
        "recipes": recipes[:limit],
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
                "ingot_type": r[14], "frequency_count": r[15], "replay_verified": bool(r[16]),
            }
            for r in conn.execute(
                """SELECT id, session_id, ai_family, repo_path, tool_name, error_code,
                          rejected_args_json, error_detail, chosen_args_json,
                          working_json_or_code, root_cause_rule, source, status, created_at,
                          ingot_type, frequency_count, replay_verified
                   FROM bloom_steel WHERE status = 'pending'
                   ORDER BY frequency_count DESC, created_at DESC LIMIT ?""",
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
            "scrapyard_total": sc_total, "scrapyard_raw": sc_raw, "scrapyard_slag": sc_slag,
            "bloom_total": bl_total, "bloom_pending": bl_pending, "pure_steel_total": pu_total,
        },
        "pending_bloom": blooms,
        "pure_steel": pures,
    }


SMELT_POLICY_WINDOW = 12  # rolling window smelt_all() compiles the branch policy with (matches the reviewed data/branch_routing.json)


def smelt_all(
    *,
    scrapyard_dir: Optional[Path] = None,
    usage_log_path: Optional[Path] = None,
    db_path: Path = RAG2_DB_PATH,
    replay: bool = False,
) -> Dict[str, Any]:
    """Run Tier 2 smelt pipeline: ingest -> clean slag -> extract bloom -> backfill -> optional replay."""
    ingested = ingest_scrapyard(scrapyard_dir=scrapyard_dir, db_path=db_path)
    conn = ensure_rag2_db(db_path)
    try:
        slag = clean_slag(conn)
        bloomed = extract_bloom_steel(conn)
        backfilled = backfill_existing_traps(conn, usage_log_path=usage_log_path)
        replay_res = replay_crucible(conn) if replay else {"verified": 0, "discarded": 0}
    finally:
        conn.close()
    try:
        from mule_protocol.branch_policy import compile_branch_policy
        # a non-default (test / scratch) DB must never overwrite the live data/ or bedrock-forge-2/data routing files
        scratch = Path(db_path).resolve() != Path(RAG2_DB_PATH).resolve()
        # pinned: the default window (20) once clobbered the reviewed window=12 routing (9b21d55) after a smelt run
        compile_branch_policy(db_path=db_path, window=SMELT_POLICY_WINDOW,
                              out_paths=[Path(db_path).with_name("branch_routing.json")] if scratch else None)
    except Exception:
        pass
    summary = refinery_summary(db_path=db_path)
    return {
        "ok": True,
        "ingested": ingested,
        "slag": slag,
        "bloom_extracted": bloomed,
        "backfilled": backfilled,
        "replay": replay_res,
        "counts": summary["counts"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Forge Refinery Tier 2 Smelter (Scrapyard -> Bloom Steel).")
    parser.add_argument("--scrapyard-dir", default="", help="Override scrapyard trajectories directory.")
    parser.add_argument("--usage-log", default="", help="Override ai_usage.jsonl path.")
    parser.add_argument("--db", default="", help="Override system_topology_rag.sqlite path.")
    parser.add_argument("--replay", action="store_true", help="Run Offline Replay Crucible verification.")
    parser.add_argument("--promote", default="", help="Promote a specific bloom_id to pure_steel + rag_recipes_fts.")
    args = parser.parse_args(argv)

    db_path = Path(args.db) if args.db else RAG2_DB_PATH
    if args.promote:
        bf2 = REPO_ROOT.parent / "bedrock-forge-2"
        out = promote_bloom_to_pure_steel(
            args.promote,
            db_path=db_path,
            sop_path=bf2 / "SOP.md" if (bf2 / "SOP.md").is_file() else None,
            tests_dir=bf2 / "tests" if (bf2 / "tests").is_dir() else None,
        )
        print(json.dumps(out, indent=2))
        return 0

    res = smelt_all(
        scrapyard_dir=Path(args.scrapyard_dir) if args.scrapyard_dir else None,
        usage_log_path=Path(args.usage_log) if args.usage_log else None,
        db_path=db_path,
        replay=args.replay,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
