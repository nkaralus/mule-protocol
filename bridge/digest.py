"""Plain-text status digest for RAG 2 (`GET /digest`): six compact sections, no HTML, no ANSI, <= DIGEST_MAX_CHARS.

CPU only: it shells out to git / nvidia-smi / tasklist and reads files; it never loads a model. bedrock-forge-2 is
only read (git, data/config JSON, its telemetry_collector imported without writing bytecode).
"""
from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
BF2_ROOT = REPO_ROOT.parent / "bedrock-forge-2"
LOG_DIR = Path.home() / ".forge_logs"
CONTENT_LOG_DIR = Path.home() / "AppData" / "Roaming" / "Minecraft Bedrock" / "logs"
DIGEST_MAX_CHARS = 9500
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
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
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
def repos_section(repos: Optional[Dict[str, Path]] = None) -> str:
    repos = repos or {"bedrock-forge-2": BF2_ROOT, "mule-protocol": REPO_ROOT}
    lines = ["[REPOS]"]
    for name, root in repos.items():
        if not (root / ".git").exists():
            lines.append(f"{name}: not a git repo ({root})")
            continue
        head = _run(["git", "-C", str(root), "log", "-1", "--format=%h %s"])
        dirty = _run(["git", "-C", str(root), "status", "--porcelain"])
        n = len([ln for ln in dirty.splitlines() if ln.strip()]) if dirty or head else 0
        lines.append(f"{name}: {head[:110] or 'unknown'} | dirty={n}")
    return "\n".join(lines)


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
    return "\n".join([
        "[GPU_AND_RAG]",
        f"gpu_mem_used,total: {gpu or 'nvidia-smi unavailable'}",
        f"llama-server pids: {', '.join(pids) if pids else 'none (idle delta 0 MB from llama)'}",
        f"rag2 :8768 {rag}",
    ])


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


def routing_section(routing_path: Path, forge2_data_path: Path, forge2_config_path: Path) -> str:
    lines = ["[BRANCH_ROUTING] branch | pass@1 | status | window_n"]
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
    except (OSError, ValueError):
        sync = "forge-2 data/branch_routing.json missing"
    cfg = "present" if forge2_config_path.is_file() else "missing"
    lines.append(f"forge-2 sync: {sync} | forge-2 config/branch_routing.json (rung policy): {cfg}")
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
                   WHERE rn = 1 ORDER BY timestamp DESC, tool_branch LIMIT 24"""
            ).fetchall()
            ref = conn.execute(
                """SELECT tool_branch, timestamp, pass_at_1 FROM branch_telemetry WHERE model_tier = 'frontier_reference'
                   ORDER BY timestamp DESC, id DESC LIMIT 1"""
            ).fetchone()
            fr = conn.execute(
                "SELECT stage, tier, pass_at_1, timestamp FROM gauntlet_telemetry ORDER BY timestamp DESC, id DESC LIMIT 1"
            ).fetchone()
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


def log_tail_section(rd_path: Path, log_dir: Path, log_lines: int = LOG_LINES) -> str:
    lines = ["[LOG_TAIL_AND_RD]"]
    rd = clean(_read_text(rd_path, RD_CHARS * 4)).strip()[:RD_CHARS] if rd_path.is_file() else ""
    lines.append(f"latest_rd.md (first {RD_CHARS} chars):" if rd else "latest_rd.md: not present")
    if rd:
        lines.append(rd)
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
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
def build_digest(*, db_path: Optional[Path] = None, repos: Optional[Dict[str, Path]] = None, routing_path: Optional[Path] = None,
                 forge2_data_path: Optional[Path] = None, forge2_config_path: Optional[Path] = None,
                 content_log_dir: Optional[Path] = None, rd_path: Optional[Path] = None, log_dir: Optional[Path] = None,
                 max_chars: int = DIGEST_MAX_CHARS) -> str:
    from bridge.rag2_store import RAG2_DB_PATH
    db = db_path or RAG2_DB_PATH
    parts = [
        repos_section(repos),
        gpu_and_rag_section(db),
        refinery_section(db),
        routing_section(routing_path or REPO_ROOT / "data" / "branch_routing.json",
                        forge2_data_path or BF2_ROOT / "data" / "branch_routing.json",
                        forge2_config_path or BF2_ROOT / "config" / "branch_routing.json"),
        telemetry_section(db, content_log_dir or CONTENT_LOG_DIR),
    ]
    head = f"RAG2 DIGEST {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n\n" + "\n\n".join(parts) + "\n\n"
    # the log tail is the elastic section: drop its oldest lines first so the six sections always fit under the cap
    n = LOG_LINES
    while True:
        text = clean(head + log_tail_section(rd_path or REPO_ROOT / "data" / "latest_rd.md", log_dir or LOG_DIR, n))
        if len(text) <= max_chars or n <= 0:
            break
        n -= 5
    if len(text) > max_chars:
        text = text[: max_chars - 14].rstrip() + "\n[truncated]\n"
    return text
