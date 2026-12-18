"""Plain-text status digest for RAG 2 (`GET /digest[?q=<term>]`): compact sections, no HTML, no ANSI, <= DIGEST_MAX_CHARS.

CPU only: it shells out to git / nvidia-smi / tasklist and reads files; it never loads a model, and every SQLite handle is opened read-only. bedrock-forge-2 is
only read (git, data/config JSON, its telemetry_collector imported without writing bytecode).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
BF2_ROOT = REPO_ROOT.parent / "bedrock-forge-2"
LOG_DIR = Path.home() / ".forge_logs"
CONTENT_LOG_DIR = Path.home() / "AppData" / "Roaming" / "Minecraft Bedrock" / "logs"
DIGEST_MAX_CHARS = 16000
MOE_LAB_NAME = "ai-local-model-moe-research-and-tool-repo"  # external MoE lab (read-only here): README + calibration + research digests
TRACKED_EXTRA = ("fluid-combat-movement", "bedrock-settlement-runtime", MOE_LAB_NAME)  # tracked when present on disk
LAB_DOC_CHARS = 700
DIRTY_CAP = 15
PENDING_CAP = 20
RECENT_N = 10
SEARCH_CAP = 12
HIGH_GPU_MB = 3000          # used VRAM at/above this with no llama-server => name the top GPU processes
REPO_LOG_LINES = 10
REPO_LOG_SCAN = 24          # newest logs inspected for per-repo mentions
RD_CHARS = 1200
LOG_LINES = 35
LOG_LINE_CHARS = 180
CONTENT_LOG_TAIL_BYTES = 2_000_000

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean(text: str) -> str:
    """Strip ANSI escapes and control characters (tab / newline kept)."""
    return _CTRL.sub("", _ANSI.sub("", text.replace("\r\n", "\n").replace("\r", "\n")))


def _run(cmd: List[str], timeout: float = 6.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # no console flash / spawn cost under pythonw
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _read_text(path: Path, limit_bytes: Optional[int] = None, tail: bool = False) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if limit_bytes and tail and size > limit_bytes:
                fh.seek(size - limit_bytes)
            raw = fh.read(limit_bytes) if limit_bytes else fh.read()
    except OSError:
        return ""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or (len(raw) > 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def _newest(directory: Path, pattern: str) -> Optional[Path]:
    try:
        files = [p for p in directory.glob(pattern) if p.is_file()]
    except OSError:
        return None
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


# ---------------------------------------------------------------- sections
def default_repos() -> Dict[str, Path]:
    repos = {"bedrock-forge-2": BF2_ROOT, "mule-protocol": REPO_ROOT}
    for name in TRACKED_EXTRA:
        root = REPO_ROOT.parent / name
        if root.is_dir():
            repos[name] = root
    return repos


def repos_section(repos: Optional[Dict[str, Path]] = None) -> str:
    repos = repos or default_repos()
    lines = ["[REPOS]"]
    for name, root in repos.items():
        if not (root / ".git").exists():
            lines.append(f"{name}: not a git repo ({root})")
            continue
        head = _run(["git", "-C", str(root), "log", "-1", "--format=%h %s"])
        dirty = [ln.strip() for ln in _run(["git", "-C", str(root), "status", "--porcelain"]).splitlines() if ln.strip()]
        n = len(dirty) if dirty or head else 0
        lines.append(f"{name}: {head[:110] or 'unknown'} | dirty={n}")
        if dirty:  # exact dirty paths, capped
            lines += [f"    {ln[:120]}" for ln in dirty[:DIRTY_CAP]]
            if len(dirty) > DIRTY_CAP:
                lines.append(f"    ... +{len(dirty) - DIRTY_CAP} more")
    return "\n".join(lines)


def _gpu_used_mb(gpu: str) -> Optional[int]:
    m = re.match(r"\s*(\d+)\s*MiB", gpu or "")
    return int(m.group(1)) if m else None


_GPU_CACHE: Dict[str, Any] = {"at": 0.0, "text": ""}
GPU_CACHE_S = 10.0


def gpu_top_processes(n: int = 3) -> str:
    """Cached for GPU_CACHE_S seconds: the two extra nvidia-smi / tasklist spawns dominate the digest's latency."""
    import time
    now = time.monotonic()
    if _GPU_CACHE["text"] and now - _GPU_CACHE["at"] < GPU_CACHE_S:
        return _GPU_CACHE["text"]
    text = _gpu_top_processes(n)
    _GPU_CACHE.update(at=now, text=text)
    return text


def _gpu_top_processes(n: int = 3) -> str:
    """Top GPU-context processes. WDDM reports per-process VRAM as N/A, so then rank by working set and say so."""
    out = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"], timeout=4)
    rows = []
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            rows.append((parts[0], Path(parts[1].replace("\\", "/")).name or parts[1], int(parts[2]) if parts[2].isdigit() else None))
    if not rows:
        return "unavailable (nvidia-smi lists no processes)"
    if any(r[2] is not None for r in rows):
        rows.sort(key=lambda r: -(r[2] or 0))
        return ", ".join(f"{name}(pid {pid}) {mb if mb is not None else '?'} MiB" for pid, name, mb in rows[:n])
    ws: Dict[str, int] = {}
    for rec in _run(["tasklist", "/FO", "CSV", "/NH"], timeout=4).splitlines():
        f = rec.strip('"').split('","')
        if len(f) >= 5 and f[1].isdigit():
            digits = re.sub(r"[^0-9]", "", f[4])
            ws[f[1]] = int(digits) // 1024 if digits else 0  # K -> MB
    rows.sort(key=lambda r: -ws.get(r[0], 0))
    return "VRAM per process N/A under WDDM; ranked by working set: " + ", ".join(
        f"{name}(pid {pid}) ws={ws.get(pid, '?')} MB" for pid, name, _ in rows[:n])


def gpu_and_rag_section(db_path: Path) -> str:
    gpu = _run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"])
    tl = _run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"])
    pids = [row.split('","')[1] for row in tl.splitlines() if row.lower().startswith('"llama-server') and '","' in row]
    from bridge.rag2_store import rag2_manifest
    try:
        m = rag2_manifest(db_path)
        rag = f"entries={m['total']} last_indexed={m['last_indexed']}"
    except Exception as exc:  # the digest must render even if the DB is locked
        rag = f"unavailable ({type(exc).__name__})"
    lines = [
        "[GPU_AND_RAG]",
        f"gpu_mem_used,total: {gpu or 'nvidia-smi unavailable'}",
        f"llama-server pids: {', '.join(pids) if pids else 'none (idle delta 0 MB from llama)'}",
    ]
    used = _gpu_used_mb(gpu)
    if not pids and used is not None and used >= HIGH_GPU_MB:
        try:
            lines.append(f"gpu top users (no llama-server, {used} MiB used): {gpu_top_processes()}")
        except Exception as exc:
            lines.append(f"gpu top users: unavailable ({type(exc).__name__})")
    lines.append(f"rag2 :8768 {rag}")
    return "\n".join(lines)


def refinery_section(db_path: Path) -> str:
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            def one(q: str) -> int:
                return int(conn.execute(q).fetchone()[0] or 0)
            scrap_raw = one("SELECT COUNT(*) FROM scrapyard WHERE status='raw'") if _has_col(conn, "scrapyard", "status") else None
            scrap_tot = one("SELECT COUNT(*) FROM scrapyard")
            bloom_tot = one("SELECT COUNT(*) FROM bloom_steel")
            bloom_pend = one("SELECT COUNT(*) FROM bloom_steel WHERE status='pending'") if _has_col(conn, "bloom_steel", "status") else None
            pure = one("SELECT COUNT(*) FROM pure_steel")
            review = one("SELECT COUNT(*) FROM rag2_entries WHERE domain='review_staging'")
            catalog = one("SELECT COUNT(*) FROM rag2_entries WHERE domain='repo_catalog'")
        finally:
            conn.close()
        slag = (scrap_tot - scrap_raw) if scrap_raw is not None else "?"
        return (f"[REFINERY]\nScrapyard raw/slag {scrap_raw}/{slag} | Bloom pending/total {bloom_pend}/{bloom_tot} | "
                f"Pure Steel {pure} | review_staging {review} | repo_catalog {catalog}")
    except Exception as exc:
        return f"[REFINERY]\nunavailable ({type(exc).__name__}: {str(exc)[:80]})"


def _has_col(conn: sqlite3.Connection, table: str, col: str) -> bool:
    return any(r[1] == col for r in conn.execute(f"PRAGMA table_info({table})"))


def _ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def _short(text: Any, n: int) -> str:
    return clean(str(text or "")).replace("\n", " ").strip()[:n]


def _payload(raw: str) -> Dict[str, Any]:
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except ValueError:
        return {}


def pending_and_recent_section(db_path: Path) -> str:
    lines = ["[PENDING_AND_RECENT_RAG2]"]
    try:
        conn = _ro(db_path)
        try:
            review = [(i, t, ts) for i, t, pj, ts in conn.execute(
                "SELECT id,title,payload_json,updated_at FROM rag2_entries WHERE domain='review_staging' ORDER BY updated_at DESC")
                if "pending" in str(_payload(pj).get("status", "pending")).lower()]
            bloom = conn.execute("SELECT id,tool_name,error_code,created_at FROM bloom_steel WHERE status='pending' ORDER BY created_at DESC").fetchall()
            recent = conn.execute("SELECT id,domain,title,payload_json,updated_at FROM rag2_entries ORDER BY updated_at DESC, id LIMIT ?", (RECENT_N,)).fetchall()
        finally:
            conn.close()
        lines.append(f"pending review_staging ({len(review)}):")
        lines += [f"  {_short(i, 60)} | {_short(t, 70)} | {str(ts)[:19]}" for i, t, ts in review[:PENDING_CAP]] or ["  none"]
        if len(review) > PENDING_CAP:
            lines.append(f"  ... +{len(review) - PENDING_CAP} more")
        lines.append(f"pending Bloom ({len(bloom)}):")
        lines += [f"  {_short(i, 60)} | {_short(tool, 50)} {_short(err, 12)} | {str(ts)[:19]}" for i, tool, err, ts in bloom[:PENDING_CAP]] or ["  none"]
        if len(bloom) > PENDING_CAP:
            lines.append(f"  ... +{len(bloom) - PENDING_CAP} more")
        lines.append(f"newest {RECENT_N} indexed: id | collection/kind | title | timestamp")
        for i, dom, title, pj, ts in recent:
            kind = _short(_payload(pj).get("kind", ""), 20)
            lines.append(f"  {_short(i, 60)} | {dom}{'/' + kind if kind else ''} | {_short(title, 60)} | {str(ts)[:19]}")
    except Exception as exc:
        lines.append(f"unavailable ({type(exc).__name__}: {str(exc)[:80]})")
    return "\n".join(lines)


def search_section(db_path: Path, q: str) -> str:
    """`/digest?q=<term>`: case-insensitive substring match over id / title / when_to_use / payload. Read-only."""
    term = _short(q, 80)
    if not term:
        return ""
    head = f"[RAG2_SEARCH q={term!r}]"
    like = "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    where = "(id LIKE ?1 ESCAPE '\\' OR title LIKE ?1 ESCAPE '\\' OR when_to_use LIKE ?1 ESCAPE '\\' OR payload_json LIKE ?1 ESCAPE '\\')"
    try:
        conn = _ro(db_path)
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM rag2_entries WHERE {where}", (like,)).fetchone()[0]
            rows = conn.execute(f"SELECT id,domain,title,when_to_use,payload_json,updated_at FROM rag2_entries WHERE {where} "
                                f"ORDER BY updated_at DESC, id LIMIT ?2", (like, SEARCH_CAP)).fetchall()
        finally:
            conn.close()
    except Exception as exc:
        return f"{head}\nunavailable ({type(exc).__name__}: {str(exc)[:80]})"
    lines = [f"{head} {total} match(es), showing {len(rows)}: id | title | snippet | tags | timestamp"]
    for i, dom, title, when, pj, ts in rows:
        pl = _payload(pj)
        tags = pl.get("tags") if isinstance(pl.get("tags"), list) else [pl.get("kind")] if pl.get("kind") else []
        tag_text = ",".join(_short(t, 18) for t in tags[:5]) or "-"
        lines.append(f"  {_short(i, 60)} | {_short(title, 60)} | {_short(when, 90) or '-'} | {dom},{tag_text} | {str(ts)[:19]}")
    if not rows:
        lines.append("  no matches")
    return "\n".join(lines)


def routing_section(routing_path: Path, forge2_data_path: Path, forge2_config_path: Path) -> str:
    lines = ["[BRANCH_ROUTING] branch | pass@1 | status | window_n"]
    routing_diff = ""
    try:
        doc = json.loads(routing_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "\n".join(lines + ["data/branch_routing.json missing or unreadable"])
    window = doc.get("window")
    mtc: Dict[str, Dict[str, Any]] = {}
    for b, p in sorted((doc.get("routing") or {}).items()):
        if b.startswith("mcp_tool_contracts:"):
            mtc[b] = p
            continue
        short = b.replace("studio_build.", "sb.")
        lines.append(f"{short[:38]} | {p.get('pass_at_1')} | {p.get('mode')} | {p.get('calls')}")
    if mtc:
        scores = [float(p.get("pass_at_1") or 0.0) for p in mtc.values()]
        modes = sorted({str(p.get("mode")) for p in mtc.values()})
        lines.append(f"mtc:* ({len(mtc)} branches): min={min(scores)} max={max(scores)} | {','.join(modes)}")
        common = Counter((round(float(p.get("pass_at_1") or 0.0), 4), str(p.get("mode"))) for p in mtc.values()).most_common(1)[0][0]
        for b, p in mtc.items():  # only exceptions to the majority (score, mode) get their own line
            if (round(float(p.get("pass_at_1") or 0.0), 4), str(p.get("mode"))) != common:
                lines.append(f"  {b.replace('mcp_tool_contracts:', 'mtc:')[:36]} | {p.get('pass_at_1')} | {p.get('mode')} | {p.get('calls')}")
    since = doc.get("since_ts")
    lines.append(f"window={window if window is not None else 'n/a'} since_ts={since or '-'} updated={str(doc.get('updated_at'))[:19]}")
    try:
        other = json.loads(forge2_data_path.read_text(encoding="utf-8"))
        same = other.get("routing") == doc.get("routing")
        sync = "IN SYNC" if same else "DIFFERS (run branch_policy --sync-forge2)"
        if not same:
            mine, theirs = doc.get("routing") or {}, other.get("routing") or {}
            diff = sorted(b for b in set(mine) | set(theirs) if mine.get(b) != theirs.get(b))
            names = [b.replace("studio_build.", "sb.").replace("mcp_tool_contracts:", "mtc:")[:40] for b in diff]
            routing_diff = f"differing branches ({len(names)}): {', '.join(names[:20])}{' ...' if len(names) > 20 else ''}"
    except (OSError, ValueError):
        sync = "forge-2 data/branch_routing.json missing"
    cfg = "present" if forge2_config_path.is_file() else "missing"
    lines.append(f"forge-2 sync: {sync} | forge-2 config/branch_routing.json (rung policy): {cfg}")
    if routing_diff:
        lines.append(f"  {routing_diff}")
    return "\n".join(lines)


def _load_collector():
    path = BF2_ROOT / "src" / "bedrock_forge_2" / "telemetry_collector.py"
    if not path.is_file():
        return None
    import importlib.util
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # read-only toward forge-2: no __pycache__ there
    try:
        spec = importlib.util.spec_from_file_location("_forge2_telemetry_collector", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses / typing helpers resolve the module by name
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        return mod
    except Exception:
        return None
    finally:
        sys.dont_write_bytecode = old


def _gauntlet_run_info(data_dir: Path, session: str, op: str) -> Tuple[str, str, str]:
    """(text_model, vision_model, fault_detail) from the newest data/gauntlet*_report*.json that carries this session."""
    try:
        files = sorted(data_dir.glob("gauntlet*report*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    except OSError:
        return "", "", ""
    for f in files[:6]:
        try:
            rep = json.loads(_read_text(f, 2_000_000))
        except ValueError:
            continue
        if not isinstance(rep, dict) or rep.get("session") != session:
            continue
        misses = ((rep.get("per_branch") or {}).get(op) or {}).get("misses") or []
        detail = next((m.get("fault_detail") or m.get("fault") for m in misses if isinstance(m, dict)), "")
        return str(rep.get("text_model") or ""), str(rep.get("vision_model") or ""), str(detail or "")
    return "", "", ""


def fault_forensics(conn: sqlite3.Connection, db_path: Path, limit: int = 6) -> List[str]:
    """Newest failing row per (branch, model, tier): run_id, model + gguf, one-line fault_detail, and the backing store."""
    lines = [f"  forensics (store: {db_path}; model / gguf / fault_detail from SQLite, legacy rows fall back to data/gauntlet*report*.json):"]
    have = {r[1] for r in conn.execute("PRAGMA table_info(branch_telemetry)").fetchall()}
    extra = ", ".join(c if c in have else "''" for c in ("model_name", "gguf", "fault_detail"))
    base = (f"""SELECT tool_branch, ai_family, model_tier, session_id, error_code, timestamp, {extra} FROM (
               SELECT *, ROW_NUMBER() OVER (PARTITION BY tool_branch, ai_family, model_tier ORDER BY timestamp DESC, id DESC) AS rn
               FROM branch_telemetry WHERE model_tier != 'frontier_reference' AND tool_branch NOT LIKE 'mcp_tool_contracts:%')
           WHERE rn = 1 AND pass_at_1 < 1 AND model_tier {{op}} 'external_lab' ORDER BY timestamp DESC LIMIT ?""")
    # production (local_qwen / local_gemma) failures come first so legacy external_lab runs can never crowd them out
    rows = conn.execute(base.format(op="!="), (limit,)).fetchall()
    lab = conn.execute(base.format(op="="), (2,)).fetchall()
    lab_n = conn.execute("SELECT COUNT(*) FROM (SELECT 1 FROM branch_telemetry WHERE model_tier = 'external_lab' "
                         "GROUP BY session_id, tool_branch)").fetchone()[0]
    if not rows and not lab:
        return lines + ["    no failing newest rows"]
    if not rows:
        lines.append("    no failing production rows")

    def fmt(row) -> str:
        br, fam, tier, session, err, ts, model_name, db_gguf, db_detail = row
        text_model, vision_model, detail = ("", "", "")
        if not (model_name and db_detail):  # legacy row (written before the columns existed): try the report JSON for this session
            text_model, vision_model, detail = _gauntlet_run_info(db_path.parent, str(session or ""), br.replace("studio_build.", ""))
        report_gguf = vision_model if fam == "local_gemma" else text_model if fam == "local_qwen" else ""
        served = model_name or db_gguf or report_gguf or tier
        gguf_note = f" [{_short(db_gguf, 40)}]" if db_gguf and db_gguf != served else ""
        detail = db_detail or detail
        return (f"    {br.replace('studio_build.', 'sb.')[:28]} | run_id={_short(session, 36) or '-'} | model={fam}/{_short(served, 40)}{gguf_note} "
                f"| {_short(err, 14) or '-'}: {_short(detail, 90) or 'no fault_detail recorded'} | {str(ts)[5:16]}")

    lines += [fmt(r) for r in rows]
    if lab_n:
        lines.append(f"  external_lab (never routed): {lab_n} (branch, run) groups; newest failing:" if lab else
                     f"  external_lab (never routed): {lab_n} (branch, run) groups, none failing")
        lines += [fmt(r) for r in lab]
    return lines


def telemetry_section(db_path: Path, content_log_dir: Path) -> str:
    lines = ["[LATEST_TELEMETRY_AND_GAUNTLET]"]
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            # Newest run per (branch, model/role): branch_telemetry carries the Stage 2B q1_adapter / inspector runs;
            # gauntlet_telemetry only holds the old frontier scorecard rows, so it is shown as one reference line.
            rows = conn.execute(
                """SELECT tool_branch, ai_family, model_tier, timestamp, pass_at_1, gbnf_forced_token_rate, error_code, n, avg_p1,
                          (SELECT error_code FROM branch_telemetry b WHERE b.tool_branch = t.tool_branch AND b.ai_family = t.ai_family
                             AND b.model_tier = t.model_tier AND b.error_code != '' GROUP BY error_code ORDER BY COUNT(*) DESC, error_code LIMIT 1)
                   FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY tool_branch, ai_family, model_tier ORDER BY timestamp DESC, id DESC) AS rn,
                                COUNT(*) OVER (PARTITION BY tool_branch, ai_family, model_tier) AS n,
                                AVG(pass_at_1) OVER (PARTITION BY tool_branch, ai_family, model_tier) AS avg_p1
                         FROM branch_telemetry WHERE model_tier != 'frontier_reference' AND tool_branch NOT LIKE 'mcp_tool_contracts:%') t
                   WHERE rn = 1 ORDER BY (model_tier = 'external_lab'), timestamp DESC, tool_branch LIMIT 24"""
            ).fetchall()
            ref = conn.execute(
                """SELECT tool_branch, timestamp, pass_at_1 FROM branch_telemetry WHERE model_tier = 'frontier_reference'
                   ORDER BY timestamp DESC, id DESC LIMIT 1"""
            ).fetchone()
            fr = conn.execute(
                "SELECT stage, tier, pass_at_1, timestamp FROM gauntlet_telemetry ORDER BY timestamp DESC, id DESC LIMIT 1"
            ).fetchone()
            try:
                forensic = fault_forensics(conn, db_path)
            except Exception as exc:  # forensics are additive: never lose the rest of the section
                forensic = [f"  forensics unavailable ({type(exc).__name__})"]
        finally:
            conn.close()
        if rows:
            lines.append(f"latest run per (branch, model/role) (newest {str(rows[0][3])[:19]}): branch | model | tier | p@1 last/avg(n) | forced | top fault")
            for br, fam, tier, ts, p1, forced, err, n, avg_p1, top in rows:
                lines.append(f"  {br.replace('studio_build.', 'sb.')[:30]} | {fam} | {tier} | {round(p1, 4)}/{round(avg_p1, 3)}({n}) | "
                             f"forced={round(forced, 4)} | {top or err or '-'} | {str(ts)[5:16]}")
        else:
            lines.append("branch_telemetry: no rows")
        if ref:
            lines.append(f"  frontier_reference newest: {ref[0].replace('studio_build.', 'sb.')} p@1={round(ref[2], 4)} {str(ref[1])[:19]}")
        if fr:
            lines.append(f"  gauntlet_telemetry newest (frontier scorecard): {fr[0]} | {fr[1]} | p@1={round(fr[2], 4)} {str(fr[3])[:19]}")
        lines += forensic
    except Exception as exc:
        lines.append(f"gauntlet: unavailable ({type(exc).__name__})")
    log = _newest(content_log_dir, "ContentLog*.txt")
    if log is None:
        lines.append("ContentLog: none found")
        return "\n".join(lines)
    mod = _load_collector()
    if mod is None:
        lines.append(f"ContentLog {log.name}: forge-2 telemetry_collector unavailable")
        return "\n".join(lines)
    try:
        text = _read_text(log, CONTENT_LOG_TAIL_BYTES, tail=True)
        res = mod.ingest(text)
        frames = res["frames"]
        s = mod.summarize(frames)
        ticks = [f for f in frames if f.get("kind") == "tick"]
        def avg(key: str):
            v = [f[key] for f in ticks if key in f]
            return round(sum(v) / len(v), 3) if v else None
        tm = s.get("tick_ms", {})
        lines.append(f"ContentLog {log.name}: frames={s['frames']} ticks={s['tick_samples']} dropped={res['dropped']}")
        lines.append(f"  wall_tick_ms avg={avg('wall_tick_ms')} script_ms avg={avg('script_ms')} tick_ms p95={tm.get('p95')} max={tm.get('max')}")
        lines.append(f"  entities mean/max={s.get('entities', {}).get('mean')}/{s.get('entities', {}).get('max')} friction={s.get('friction') or {}}")
    except Exception as exc:
        lines.append(f"ContentLog {log.name}: ingest failed ({type(exc).__name__})")
    return "\n".join(lines)


PACK_DIRS = ("development_behavior_packs", "development_resource_packs", "behavior_packs", "resource_packs")
_LOG_LINE = re.compile(r"^\d\d:\d\d:\d\d\[([^\]]+)\]\[(error|warning)\]-(.*)", re.I)
_PACK_PATH = re.compile(r"/(?:development_)?(?:behavior|resource)_packs/([^/ |]+)")


def mojang_roots() -> List[Path]:
    home = Path.home() / "AppData"
    roots = sorted((home / "Roaming" / "Minecraft Bedrock" / "Users").glob("*/games/com.mojang"))
    roots += sorted((home / "Local" / "Packages").glob("Microsoft.Minecraft*/LocalState/games/com.mojang"))
    return [r for r in roots if r.is_dir()]


def _root_label(root: Path) -> str:
    owner = root.parent.parent  # <...>/Users/<id>/games/com.mojang or <...>/Packages/<pkg>/LocalState/games/com.mojang
    if owner.parent.name == "Users":
        return f"Users/{owner.name[-6:]}"
    return next((x[:24] for x in root.parts if x.startswith("Microsoft.Minecraft")), owner.name[:24])


def _scan_packs(root: Path) -> List[Tuple[str, str, str, str]]:
    """(uuid, version, name, kind/folder) for every pack manifest one level under the pack folders."""
    out = []
    for d in PACK_DIRS:
        try:
            manifests = list((root / d).glob("*/manifest.json"))
        except OSError:
            continue
        for m in manifests:
            hdr = (_payload(_read_text(m, 200_000)).get("header") or {})
            ver = hdr.get("version")
            out.append((str(hdr.get("uuid", "")).lower(), ".".join(map(str, ver)) if isinstance(ver, list) else str(ver or "?"),
                        str(hdr.get("name", m.parent.name)), f"{d}/{m.parent.name}"))
    return [r for r in out if r[0]]


def _pack_of(category: str, msg: str) -> str:
    first = msg.split(" | ")[0].strip()
    br = re.match(r"\[([^\]]{1,40})\]", msg)
    path = _PACK_PATH.search(msg.replace("\\", "/"))
    if br:
        return br.group(1)
    if path:
        return path.group(1)[:30]
    if " | " in msg and not re.fullmatch(r"[a-z0-9_]+", first):
        return first[:30]
    return f"({category})"


def packs_and_logs_section(content_log_dir: Path, roots: Optional[Sequence[Path]] = None) -> str:
    lines = ["[PACKS_AND_LOGS]"]
    roots = list(mojang_roots() if roots is None else roots)
    seen: Dict[str, Dict[str, List[str]]] = {}
    sentinel: List[str] = []
    for root in roots:
        label = _root_label(root)
        found = None
        for uuid, ver, name, where in _scan_packs(root):
            seen.setdefault(uuid, {}).setdefault(ver, []).append(f"{label}:{where.split('/')[-1][:22]}")
            if "forge_sentinel" in (name + where).lower() and "resource" not in where.split("/")[0]:
                found = ver
        sentinel.append(f"{label}={found or 'absent'}")
    lines.append(f"com.mojang roots ({len(roots)}); forge_sentinel BP version: {', '.join(sentinel) or 'n/a'}")
    clash = [(u, v) for u, v in seen.items() if len(v) > 1]
    if clash:
        lines.append(f"version-mismatched duplicate UUIDs ({len(clash)}):")
        for u, v in clash[:8]:
            lines.append(f"  {u[:13]}.. " + " vs ".join(f"{ver} [{', '.join(w[:2])}]" for ver, w in sorted(v.items())))
    else:
        lines.append("version-mismatched duplicate UUIDs: none")
    log = _newest(content_log_dir, "ContentLog*.txt")
    if log is None:
        lines.append("ContentLog: none found")
        return "\n".join(lines)
    counts: Dict[str, List[int]] = {}
    for ln in _read_text(log, CONTENT_LOG_TAIL_BYTES, tail=True).splitlines():
        m = _LOG_LINE.match(ln)
        if not m or "FORGE_TEL" in ln:
            continue
        c = counts.setdefault(_pack_of(m.group(1), m.group(3)), [0, 0])
        c[0 if m.group(2).lower() == "error" else 1] += 1
    lines.append(f"{log.name}: errors={sum(c[0] for c in counts.values())} warnings={sum(c[1] for c in counts.values())} (per pack, errors/warnings):")
    top = sorted(counts.items(), key=lambda kv: -(kv[1][0] * 1000 + kv[1][1]))
    lines += [f"  {name[:32]}: {e}/{w}" for name, (e, w) in top[:8]] or ["  clean"]
    if len(top) > 8:
        lines.append(f"  ... +{len(top) - 8} more packs")
    return "\n".join(lines)


_BANNER = re.compile(r"^(\*{4,}|={4,}|-{6,}|Windows PowerShell transcript|Transcript started|Username:|RunAs User:|Configuration Name:|"
                    r"Machine:|Host Application:|Process ID:|PSVersion:|PSEdition:|PSCompatibleVersions:|BuildVersion:|CLRVersion:|"
                    r"WSManStackVersion:|PSRemotingProtocolVersion:|SerializationVersion:|Start time:|End time:|Command start time:)", re.I)


def _research_digest(rd_path: Path, extra_dirs: Iterable[Path]) -> Tuple[Optional[Path], List[str]]:
    if rd_path.is_file():
        return rd_path, []
    dirs: List[Path] = []
    env = os.environ.get("FORGE_RESEARCH_DIR")
    for d in ([Path(env)] if env else []) + list(extra_dirs):
        if d not in dirs:
            dirs.append(d)
    pat = re.compile(r"research|digest|(^|[_.-])rd([_.-]|$)", re.I)
    cands = []
    for d in dirs:
        try:
            cands += [f for f in d.glob("*.md") if f.is_file() and f.name not in (rd_path.name, "latest_rd.md") and pat.search(f.name)]  # the configured name is rd_path itself
        except OSError:
            pass
    return (max(cands, key=lambda f: f.stat().st_mtime) if cands else None), [str(d) for d in dirs]


_TYPO = re.compile(r"CommandNotFoundException|is not recognized as the name of a cmdlet|^\s*(At line:\d+ char:\d+|\+ (CategoryInfo|FullyQualifiedErrorId|~+)\b)", re.I)
_TRANSCRIPT_NOISE = re.compile(r"^(Forge log:|Resume this session with|claude --resume\b|PS [A-Za-z]:\\[^>]*>\s*$)", re.I)


def _is_typo_transcript(lines: Sequence[str]) -> bool:
    """A shell transcript whose only substance is a mistyped command (claide ...) and its not-recognized error."""
    real = [ln for ln in lines if not _TRANSCRIPT_NOISE.match(ln.strip())]
    errs = [ln for ln in real if _TYPO.search(ln) or re.match(r"^\S+ : The term '", ln.strip()) or ln.strip().startswith(("or operable program", "the spelling of the name", "At line:", "+ "))]
    prompts = [ln for ln in real if re.match(r"^PS [A-Za-z]:\\.*>\s*\S+", ln.strip())]
    # every prompt line either is the typo itself or a plain relaunch; no other output
    return bool(errs) and len(real) - len(errs) - len(prompts) <= 1


def _mentions_repo(lines: Sequence[str], name: str, home: Optional[Path] = None) -> bool:
    """The repo folder name as a path component (`...\\name`, `.../name`, `PS C:\\Users\\x\\name>`) or as a standalone word."""
    low = name.lower()
    pat = re.compile(r"(^|[\\/\s\"'`(\[,;=])" + re.escape(low) + r"($|[\\/>\s\"'`)\],;:.])")
    return any(low in ln.lower() and pat.search(ln.lower()) for ln in lines)


def _repo_log_tails(log_dir: Path, names: Sequence[str]) -> List[str]:
    """Last REPO_LOG_LINES non-banner lines of the NEWEST (mtime) log that mentions each tracked repo.
    Empty / banner-only transcripts and typo transcripts (`claide` -> not recognized) are never candidates."""
    try:
        logs = sorted((f for f in log_dir.glob("*.log") if f.is_file()), key=lambda f: f.stat().st_mtime, reverse=True)[:REPO_LOG_SCAN]
    except OSError:
        return []
    bodies: Dict[Path, List[str]] = {}
    for f in logs:
        lines = [ln.rstrip() for ln in clean(_read_text(f, 200_000, tail=True)).split("\n") if ln.strip() and not _BANNER.match(ln.strip())]
        substantive = [ln for ln in lines if not _TRANSCRIPT_NOISE.match(ln.strip())]
        if not substantive or _is_typo_transcript(lines):
            continue
        bodies[f] = lines
    out: List[str] = []
    for name in names:
        hit = next((f for f in logs if f in bodies and _mentions_repo(bodies[f], name)), None)
        if hit is None:
            out.append(f"repo log {name}: no log mentions it")
            continue
        stamp = datetime.fromtimestamp(hit.stat().st_mtime).strftime("%m-%d %H:%M")
        out.append(f"repo log {name} <- {hit.name} (mtime {stamp}; last {REPO_LOG_LINES} non-banner lines):")
        out += [f"  {ln[:LOG_LINE_CHARS]}" for ln in bodies[hit][-REPO_LOG_LINES:]]
    return out


def lab_docs_lines(lab_root: Optional[Path]) -> List[str]:
    """README.md, calibration/build_corpus.md and the newest research/*.md of the MoE lab repo (read-only, capped)."""
    if lab_root is None or not lab_root.is_dir():
        return []
    out = [f"MoE lab {lab_root.name}:"]
    docs: List[Tuple[str, Optional[Path]]] = [("README.md", lab_root / "README.md"), ("calibration/build_corpus.md", lab_root / "calibration" / "build_corpus.md"),
                                              ("research/*.md", _newest(lab_root / "research", "*.md"))]
    for label, path in docs:
        if path is None or not path.is_file():
            out.append(f"  {label}: not present")
            continue
        body = " ".join(clean(_read_text(path, LAB_DOC_CHARS * 4)).split())[:LAB_DOC_CHARS]
        out.append(f"  {label}{'' if label == path.name or label.startswith(('README', 'calib')) else ' -> ' + path.name} (first {LAB_DOC_CHARS} chars): {body}")
    return out


def log_tail_section(rd_path: Path, log_dir: Path, log_lines: int = LOG_LINES, repo_names: Sequence[str] = (),
                     research_dirs: Iterable[Path] = (), lab_root: Optional[Path] = None) -> str:
    lines = ["[LOG_TAIL_AND_RD]"]
    rd_file, searched = _research_digest(rd_path, research_dirs)
    rd = clean(_read_text(rd_file, RD_CHARS * 4)).strip()[:RD_CHARS] if rd_file else ""
    if rd:
        lines.append(f"latest_rd.md (first {RD_CHARS} chars):" if rd_file == rd_path else f"research digest {rd_file.name} (newest *.md; first {RD_CHARS} chars):")
        lines.append(rd)
    else:
        lines.append("latest_rd.md: not present" + (f" (no research *.md in: {'; '.join(searched)})" if searched else ""))
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    lines += lab_docs_lines(lab_root)
    lines += _repo_log_tails(log_dir, repo_names)
    newest = _newest(log_dir, "*.log")
    if newest is None:
        lines.append(f"forge log: none in {log_dir} (run scripts/start_forge_log.ps1)")
    else:
        body = clean(_read_text(newest, 400_000, tail=True)).split("\n")
        tail = [ln.rstrip()[:LOG_LINE_CHARS] for ln in body if ln.strip()][-log_lines:]
        lines.append(f"forge log {newest.name} (last {len(tail)} lines):")
        lines += tail
    return "\n".join(lines)


# ---------------------------------------------------------------- assembly
def _safe(name: str, fn: Callable[[], str]) -> str:
    try:
        return fn()
    except Exception as exc:  # one broken section must never take the whole digest down
        return f"[{name}]\nunavailable ({type(exc).__name__}: {str(exc)[:80]})"


def build_digest(*, db_path: Optional[Path] = None, repos: Optional[Dict[str, Path]] = None, routing_path: Optional[Path] = None,
                 forge2_data_path: Optional[Path] = None, forge2_config_path: Optional[Path] = None,
                 content_log_dir: Optional[Path] = None, rd_path: Optional[Path] = None, log_dir: Optional[Path] = None,
                 max_chars: int = DIGEST_MAX_CHARS, q: str = "", mojang_roots_override: Optional[Sequence[Path]] = None) -> str:
    from bridge.rag2_store import RAG2_DB_PATH
    db = db_path or RAG2_DB_PATH
    repos = repos or default_repos()
    clog = content_log_dir or CONTENT_LOG_DIR
    rd = rd_path or REPO_ROOT / "data" / "latest_rd.md"
    logs = log_dir or LOG_DIR
    jobs: List[Tuple[str, Callable[[], str]]] = [
        ("REPOS", lambda: repos_section(repos)),
        ("GPU_AND_RAG", lambda: gpu_and_rag_section(db)),
        ("REFINERY", lambda: refinery_section(db)),
        ("PENDING_AND_RECENT_RAG2", lambda: pending_and_recent_section(db)),
        ("BRANCH_ROUTING", lambda: routing_section(routing_path or REPO_ROOT / "data" / "branch_routing.json",
                                                   forge2_data_path or BF2_ROOT / "data" / "branch_routing.json",
                                                   forge2_config_path or BF2_ROOT / "config" / "branch_routing.json")),
        ("LATEST_TELEMETRY_AND_GAUNTLET", lambda: telemetry_section(db, clog)),
        ("PACKS_AND_LOGS", lambda: packs_and_logs_section(clog, mojang_roots_override)),
    ]
    if q.strip():
        jobs.insert(4, ("RAG2_SEARCH", lambda: search_section(db, q)))
    with ThreadPoolExecutor(max_workers=6) as pool:  # git / nvidia-smi / log parsing overlap instead of adding up
        parts = [f.result() for f in [pool.submit(_safe, name, fn) for name, fn in jobs]]
    head = f"RAG2 DIGEST {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n\n" + "\n\n".join(parts) + "\n\n"
    # the log tail is the elastic section: drop its oldest lines first so every section always fits under the cap
    n = LOG_LINES
    while True:
        text = clean(head + log_tail_section(rd, logs, n, repo_names=list(repos), research_dirs=[rd.parent, REPO_ROOT / "research", logs],
                                                        lab_root=repos.get(MOE_LAB_NAME)))
        if len(text) <= max_chars or n <= 0:
            break
        n -= 5
    if len(text) > max_chars:
        text = text[: max_chars - 14].rstrip() + "\n[truncated]\n"
    return text
