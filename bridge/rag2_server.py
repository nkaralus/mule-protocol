"""Standalone RAG 2 Server on 127.0.0.1:8768.

Serves System Paths, Models & VRAM, 10.2.2.0/24 Telemetry Bus,
MCP Tool Contracts, and Client Configs from data/system_topology_rag.sqlite.
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bridge.rag2_store import rag2_manifest, rag2_review_approve, rag2_review_reject, rag2_search, rag2_write  # noqa: E402
from mule_protocol.branch_report import branch_scorecard  # noqa: E402
from mule_protocol.export_bench import export_all as export_bench_datasets  # noqa: E402
from mule_protocol.ticket import query_unfixed_issue_hunter_tickets  # noqa: E402
from mule_protocol.smelt import (  # noqa: E402
    promote_bloom_to_pure_steel,
    reject_bloom,
    query_refinery,
    refinery_summary,
    smelt_all,
)

BF2_ROOT = REPO_ROOT.parent / "bedrock-forge-2"


def _session_path(value, suffixes):
    """Caller-supplied file path for session_gbnf: must be a *.json/*.sqlite file inside this repo, forge-2, or MULE_GBNF_EXTRA_ROOTS."""
    import os
    if not value:
        return None
    p = Path(str(value)).resolve()
    roots = [REPO_ROOT.resolve(), BF2_ROOT.resolve()] + [Path(x).resolve() for x in os.environ.get("MULE_GBNF_EXTRA_ROOTS", "").split(os.pathsep) if x]
    if p.suffix.lower() not in suffixes or not any(p == r or r in p.parents for r in roots):
        raise ValueError(f"path not allowed: {value}")
    return p


def session_gbnf(payload):
    """POST /api/constrain/session_gbnf {ticket, geo_json_path?, bus_db_path?, clamps_path?} -> {ok, grammar, bones, ...}."""
    from mule_protocol.constrain import compile_session_gbnf_report
    ticket = payload.get("ticket")
    if not isinstance(ticket, dict):
        raise ValueError("ticket (mule.shop_ticket/v1 object) is required")
    geo = _session_path(payload.get("geo_json_path"), {".json"})
    bus = _session_path(payload.get("bus_db_path"), {".sqlite", ".db"})
    clamps = _session_path(payload.get("clamps_path"), {".json"})
    rep = compile_session_gbnf_report(ticket, geo, bus, clamps)
    return {"ok": True, **rep}

HOST = "127.0.0.1"
PORT = 8768

HTML_CONSOLE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>RAG 2: System, Models, Telemetry Bus &amp; Tool Contracts</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
    .wrap { max-width: 1100px; margin: 0 auto; }
    h1 { margin: 0 0 8px 0; font-size: 22px; color: #38bdf8; }
    .sub { font-size: 13px; color: #94a3b8; margin-bottom: 14px; }
    .pills { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
    .pill { background: #1e293b; border: 1px solid #334155; color: #cbd5e1; padding: 6px 12px; border-radius: 999px; cursor: pointer; font-size: 12px; }
    .pill.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
    .bar { display: flex; gap: 8px; margin-bottom: 14px; }
    input { flex: 1; background: #1e293b; border: 1px solid #334155; color: #f8fafc; padding: 8px 12px; border-radius: 6px; font-size: 14px; }
    button { background: #0284c7; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; margin-bottom: 10px; }
    .card h3 { margin: 0 0 6px 0; font-size: 15px; color: #7dd3fc; }
    .meta { font-size: 12px; color: #94a3b8; margin-bottom: 6px; }
    pre { background: #0f172a; padding: 10px; border-radius: 6px; overflow: auto; font-size: 12px; margin: 0; color: #cbd5e1; }
  </style>
</head>
<body>
<div class="wrap">
  <h1>RAG 2: System, Models, Telemetry Bus &amp; Tool Contracts</h1>
  <div id="manifest" class="sub">Loading manifest...</div>
  <div class="card" style="border-color:#38bdf8;margin-bottom:16px;">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
      <h3 style="color:#38bdf8;margin:0;">AI Tool Bench / Refinery (<code>Scrapyard -&gt; Bloom Steel -&gt; Pure Steel</code>)</h3>
      <div style="display:flex;gap:8px;">
        <button style="background:#0ea5e9;padding:5px 10px;font-size:12px;" onclick="runSmelt()">Smelt Scrapyard</button>
        <button style="background:#8b5cf6;padding:5px 10px;font-size:12px;" onclick="exportDataset()">Export Local AI Dataset</button>
      </div>
    </div>
    <div id="refineryCounts" class="sub" style="margin:0 0 8px 0;">Loading refinery counts...</div>
    <div id="refineryStatus" class="sub" style="margin:0 0 8px 0;color:#4ade80;"></div>
    <div id="bloomQueue" class="sub" style="margin:0;">Loading Bloom Steel ingots...</div>
  </div>
  <div class="card" style="border-color:#f59e0b;margin-bottom:16px;">
    <h3 style="color:#fbbf24;margin:0 0 8px 0;">Under Review Queue (<code>review_staging</code>)</h3>
    <div id="reviewQueue" class="sub" style="margin:0;">Loading review queue...</div>
  </div>
  <div class="pills" id="pills">
    <button class="pill active" onclick="setDomain('', this)">All</button>
    <button class="pill" onclick="setDomain('pc_paths', this)">pc_paths</button>
    <button class="pill" onclick="setDomain('models_and_vram', this)">models_and_vram</button>
    <button class="pill" onclick="setDomain('telemetry_bus', this)">telemetry_bus</button>
    <button class="pill" onclick="setDomain('mcp_tool_contracts', this)">mcp_tool_contracts</button>
    <button class="pill" onclick="setDomain('client_configs', this)">client_configs</button>
    <button class="pill" onclick="setDomain('review_staging', this)">review_staging</button>
    <button class="pill" onclick="setDomain('distilled_patterns', this)">distilled_patterns</button>
  </div>
  <div class="bar">
    <input id="q" placeholder="Search paths, ports, 10.2.2.0/24, visual_gate_check..." onkeydown="if(event.key==='Enter')doSearch()">
    <button onclick="doSearch()">Search RAG 2</button>
  </div>
  <div id="results"></div>
</div>
<script>
let currentDomain = '';
function setDomain(dom, el) {
  currentDomain = dom;
  document.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
  el.classList.add('active');
  doSearch();
}
async function loadManifest() {
  const res = await fetch('/api/rag2/manifest');
  const d = await res.json();
  const counts = Object.entries(d.domains || {}).map(([k, v]) => `${k}: ${v}`).join(' | ');
  document.getElementById('manifest').textContent = `DB: ${d.db_path} | Total: ${d.total} | ${counts} | Last indexed: ${d.last_indexed || 'never'}`;
}
async function doSearch() {
  const q = encodeURIComponent(document.getElementById('q').value);
  const dom = encodeURIComponent(currentDomain);
  const res = await fetch(`/api/rag2/search?q=${q}&domain=${dom}&limit=25`);
  const data = await res.json();
  const root = document.getElementById('results');
  root.innerHTML = '';
  for (const r of (data.results || [])) {
    const div = document.createElement('div');
    div.className = 'card';
    div.innerHTML = `<h3>${r.title}</h3>
      <div class="meta"><b>${r.domain}</b> | id: ${r.id} | when: ${r.when_to_use}</div>
      <pre>${JSON.stringify(r.payload, null, 2)}</pre>`;
    root.appendChild(div);
  }
}
async function loadReviewQueue() {
  const res = await fetch('/api/rag2/search?domain=review_staging&limit=25');
  const data = await res.json();
  const q = document.getElementById('reviewQueue');
  const items = data.results || [];
  if (!items.length) {
    q.innerHTML = '<span style="color:#94a3b8;">No items pending review.</span>';
    return;
  }
  q.innerHTML = '';
  for (const r of items) {
    const row = document.createElement('div');
    row.style.cssText = 'border-top:1px solid #334155;padding:8px 0;margin-top:6px;';
    row.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div><b>${r.title}</b> <span style="color:#94a3b8;font-size:12px;">(${r.id})</span></div>
        <div style="display:flex;gap:6px;">
          <button style="background:#16a34a;padding:4px 10px;font-size:12px;" onclick="approveItem('${r.id}')">Approve -&gt; Distilled Patterns</button>
          <button style="background:#dc2626;padding:4px 10px;font-size:12px;" onclick="rejectItem('${r.id}')">Reject</button>
        </div>
      </div>
      <pre style="margin-top:6px;">${JSON.stringify(r.payload, null, 2)}</pre>`;
    q.appendChild(row);
  }
}
async function approveItem(id) {
  await fetch('/api/rag2/review/approve', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({id})});
  await loadManifest(); await loadReviewQueue(); await doSearch();
}
async function rejectItem(id) {
  await fetch('/api/rag2/review/reject', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({id, reason:'rejected in console'})});
  await loadManifest(); await loadReviewQueue(); await doSearch();
}
async function loadRefinery() {
  const res = await fetch('/api/refinery/summary');
  const d = await res.json();
  const c = d.counts || {};
  document.getElementById('refineryCounts').textContent =
    `Scrapyard: ${c.scrapyard_total || 0} (raw: ${c.scrapyard_raw || 0}, slag: ${c.scrapyard_slag || 0}) -> Bloom Steel: ${c.bloom_total || 0} (pending: ${c.bloom_pending || 0}) -> Pure Steel: ${c.pure_steel_total || 0}`;
  const bq = document.getElementById('bloomQueue');
  const items = d.pending_bloom || [];
  if (!items.length) {
    bq.innerHTML = '<span style="color:#94a3b8;">No pending Bloom Steel ingots. Click Smelt Scrapyard to process new trajectories.</span>';
    return;
  }
  bq.innerHTML = '';
  for (const b of items) {
    const row = document.createElement('div');
    row.style.cssText = 'border-top:1px solid #334155;padding:8px 0;margin-top:6px;';
    row.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div><b>${b.tool_name}</b> <span style="color:#f87171;">[${b.error_code || 'TRAP'}]</span> <span style="color:#38bdf8;font-size:12px;">[${b.ingot_type || 'dpo_single'} | freq=${b.frequency_count || 1}${b.replay_verified ? ' | REPLAY_OK' : ''}]</span> <span style="color:#94a3b8;font-size:12px;">(${b.id})</span></div>
        <button style="background:#16a34a;padding:4px 10px;font-size:12px;" onclick="forgePureSteel('${b.id}')">Forge Into Pure Steel</button>
        <button style="background:#dc2626;padding:4px 10px;font-size:12px;" onclick="rejectBloom('${b.id}')">Reject</button>
      </div>
      <div class="meta" style="margin-top:4px;">Rule: ${b.root_cause_rule}</div>
      <pre style="margin-top:4px;">REJECTED: ${b.rejected_args}\nERROR: ${b.error_detail}\nCHOSEN: ${b.chosen_args}</pre>`;
    bq.appendChild(row);
  }
}
async function runSmelt() {
  const res = await fetch('/api/refinery/smelt', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
  const d = await res.json();
  document.getElementById('refineryStatus').textContent = `Smelted: ingested=${(d.ingested||{}).inserted||0}, bloom=${d.bloom_extracted||0}`;
  await loadRefinery(); await loadManifest();
}
async function forgePureSteel(bloomId) {
  const res = await fetch('/api/refinery/forge', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({bloom_id: bloomId})});
  const d = await res.json();
  document.getElementById('refineryStatus').textContent = d.ok ? `Forged ${d.pure_id} (SOP updated: ${d.sop_updated})` : `Error: ${d.error}`;
  await loadRefinery(); await loadManifest(); await doSearch();
}
async function rejectBloom(bloomId) {
  const res = await fetch('/api/refinery/reject', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({bloom_id: bloomId})});
  const d = await res.json();
  document.getElementById('refineryStatus').textContent = d.ok ? `Rejected ${d.bloom_id} (${d.status})` : `Error: ${d.error}`;
  await loadRefinery(); await loadManifest();
}
async function exportDataset() {
  const res = await fetch('/api/refinery/export', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
  const d = await res.json();
  document.getElementById('refineryStatus').textContent = d.ok ? `Exported SFT (${d.sft_count}), DPO Syntax (${d.dpo_syntax_count}), DPO Gates (${d.dpo_gates_count})` : `Error: ${d.error}`;
}
loadManifest();
loadRefinery();
loadReviewQueue();
doSearch();
</script>
</body>
</html>"""


class Rag2Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, content_type: str, data: bytes):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code: int, obj: dict):
        self._send(code, "application/json", json.dumps(obj, indent=2).encode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(200, "text/html; charset=utf-8", HTML_CONSOLE.encode("utf-8"))
        elif parsed.path == "/digest":
            from bridge.digest import build_digest
            q = parse_qs(parsed.query).get("q", [""])[0].strip()[:80]  # optional read-only keyword search
            self._send(200, "text/plain; charset=utf-8", (build_digest(q=q) if q else build_digest()).encode("utf-8"))
        elif parsed.path == "/api/rag2/manifest":
            self._json(200, rag2_manifest())
        elif parsed.path == "/api/rag2/search":
            qs = parse_qs(parsed.query)
            q = qs.get("q", [""])[0]
            dom = qs.get("domain", [""])[0]
            try:
                lim = int(qs.get("limit", ["12"])[0])
            except ValueError:
                lim = 12
            self._json(200, rag2_search(q, dom, lim))
        elif parsed.path == "/api/refinery/summary":
            self._json(200, refinery_summary())
        elif parsed.path == "/api/refinery/query":
            qs = parse_qs(parsed.query)
            q = qs.get("q", [""])[0]
            try:
                lim = int(qs.get("limit", ["5"])[0])
            except ValueError:
                lim = 5
            res = query_refinery(q, limit=lim)
            res["issue_hunter_tickets"] = query_unfixed_issue_hunter_tickets(limit=lim)
            self._json(200, res)
        elif parsed.path == "/api/refinery/branches":
            self._json(200, branch_scorecard())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8") if length else "{}")
        except Exception as exc:
            self._json(400, {"ok": False, "error": str(exc)})
            return
        if self.path == "/api/rag2/write":
            try:
                self._json(200, rag2_write(payload))
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
        elif self.path == "/api/rag2/search":
            self._json(200, rag2_search(
                str(payload.get("query", payload.get("q", ""))),
                str(payload.get("domain", "")),
                int(payload.get("limit", 12)),
            ))
        elif self.path == "/api/rag2/review/approve":
            try:
                self._json(200, rag2_review_approve(str(payload.get("id", ""))))
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
        elif self.path == "/api/rag2/review/reject":
            try:
                self._json(200, rag2_review_reject(str(payload.get("id", "")), str(payload.get("reason", ""))))
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
        elif self.path == "/api/refinery/smelt":
            self._json(200, smelt_all())
        elif self.path == "/api/refinery/forge":
            try:
                bloom_id = str(payload.get("bloom_id") or payload.get("id") or "")
                sop_path = BF2_ROOT / "SOP.md" if (BF2_ROOT / "SOP.md").is_file() else None
                tests_dir = BF2_ROOT / "tests" if (BF2_ROOT / "tests").is_dir() else None
                self._json(200, promote_bloom_to_pure_steel(bloom_id, sop_path=sop_path, tests_dir=tests_dir))
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
        elif self.path == "/api/refinery/reject":
            try:
                self._json(200, reject_bloom(str(payload.get("bloom_id") or payload.get("id") or ""), reason=str(payload.get("reason") or "")))
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
        elif self.path == "/api/refinery/export":
            self._json(200, export_bench_datasets())
        elif self.path == "/api/constrain/session_gbnf":
            try:
                self._json(200, session_gbnf(payload))
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
        else:
            self._json(404, {"error": "not found"})


if __name__ == "__main__":
    ThreadingHTTPServer((HOST, PORT), Rag2Handler).serve_forever()
