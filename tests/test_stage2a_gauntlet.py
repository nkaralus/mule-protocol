"""Stage 2A gauntlet: new branches, --samples, llama.cpp legs, teardown / VRAM assertions, vision leg (no model, no GPU)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mule_protocol import branch_policy, branch_report, gauntlet_bench as G


def _by_request(tasks):
    return {t["request"]: t for t in tasks}


# ---------------------------------------------------------------- tasks / CLI
@pytest.mark.parametrize("op", ["compile_geo_archetype", "compile_geo_part", "mesh_mirror"])
def test_stage2a_text_tasks_are_valid_against_the_forge2_contract(op):
    tasks = G.build_tasks((op,), 12)
    assert len(tasks) == 12 and len({t["request"] for t in tasks}) == 12
    for t in tasks:
        ok, fault = G.score_task(t, json.dumps(t["expected"], separators=(",", ":")))
        assert ok, (t["id"], fault)
        assert G.task_grammar(t)["keys"][0] == "op"


def test_archetype_tasks_cover_every_archetype_and_part_parent_differs_from_bone():
    arch = {t["expected"]["archetype"] for t in G.build_tasks(("compile_geo_archetype",), 12)}
    assert arch == {"biped", "quadruped", "hull"}
    for t in G.build_tasks(("compile_geo_part",), 12):
        assert t["expected"]["bone"] != t["expected"]["parent"]


def test_samples_alias_and_default_branch_set_unchanged(capsys):
    assert G.main(["--samples", "3", "--branches", "compile_geo_part", "--dump-tasks"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 3
    assert "compile_geo_part" not in G.BRANCHES and "compile_geo_part" in G.TEXT_OPS  # the 9-branch default run is untouched
    assert G.STAGE_2A_BRANCHES == ("compile_geo_archetype", "compile_geo_part", "mesh_mirror", "render_rig_views")


def test_hf_backend_rejects_llama_only_branch(capsys):
    assert G.main(["--branches", "render_rig_views"]) == 2
    assert "render_rig_views" in capsys.readouterr().out


# ---------------------------------------------------------------- forced-token probe, vram in the scorecard
class _FakeLlama:
    vram_baseline_mb = 1000

    def __init__(self):
        self.used = 1000

    def __call__(self, system, user):
        req = user.split("Request: ")[1].split("\n")[0]
        return json.dumps(_by_request(G.build_tasks(("mesh_mirror",), 4))[req]["expected"]), ["{", "op", "}"], 12.0

    def measure_forced(self, system, user, gram, text, pieces):
        return 1, 4, "llama_cpp_gbnf"

    def sample_vram(self):
        self.used += 100
        return self.used


def test_run_gauntlet_uses_real_probe_sampler_and_reports_vram(tmp_path):
    db = tmp_path / "rag.sqlite"
    res = G.run_gauntlet(_FakeLlama(), branches=("mesh_mirror",), per_branch=4, db_path=db, log=True, frontier_roots=[])
    c = res["per_branch"]["mesh_mirror"]
    assert c["pass_at_1"] == 1.0 and c["gbnf_forced_token_rate"] == 0.25
    assert c["forced_rate_source"] == "llama_cpp_gbnf" and c["avg_latency_ms"] == 12.0
    assert c["vram_delta_mb"] == 400  # peak 1400 over the 1000 baseline
    import sqlite3
    con = sqlite3.connect(str(db))
    assert {r[0] for r in con.execute("SELECT forced_rate_source FROM branch_telemetry")} == {"llama_cpp_gbnf"}


def test_fault_of_a_first_attempt_that_passes_on_retry_is_not_blanked(tmp_path):
    tasks = G.build_tasks(("mesh_mirror",), 2)
    exp = {t["request"]: t["expected"] for t in tasks}
    calls = {}

    def gen(system, user):
        req = user.split("Request: ")[1].split("\n")[0]
        calls[req] = calls.get(req, 0) + 1
        good = dict(exp[req])
        if calls[req] == 1:
            good["about"] = round(good["about"] + 1.0, 1)  # first attempt wrong value, the NAK retry fixes it
        return json.dumps(good), ["{"], 1.0

    res = G.run_gauntlet(gen, branches=("mesh_mirror",), per_branch=2, db_path=tmp_path / "r.sqlite", log=False, frontier_roots=[])
    c = res["per_branch"]["mesh_mirror"]
    assert c["pass_at_1"] == 0.0 and c["pass_after_retry"] == 1.0 and c["top_faults"] == {"WRONG_VALUE": 2}


def test_plain_callable_keeps_hf_estimate_and_null_vram(tmp_path):
    t = {x["request"]: x for x in G.build_tasks(("mesh_mirror",), 2)}
    res = G.run_gauntlet(lambda s, u: (json.dumps(t[u.split("Request: ")[1].split("\n")[0]]["expected"]), ["{"], 3.0),
                         branches=("mesh_mirror",), per_branch=2, db_path=tmp_path / "r.sqlite", log=False, frontier_roots=[])
    c = res["per_branch"]["mesh_mirror"]
    assert c["forced_rate_source"] == "hf_estimate" and c["vram_delta_mb"] is None


def test_whitespace_only_difference_is_not_a_grammar_intervention(monkeypatch):
    spaced = '{"op": "compile_geo_part", "bone": "a b", "origin": [0.3, -3.0]}'
    compact = '{"op":"compile_geo_part","bone":"a b","origin":[0.3,-3.0]}'
    assert "".join(G._compact(spaced)) == compact  # spaces inside the string value "a b" are kept
    gen = G._LlamaGenerator("http://x")
    monkeypatch.setattr(gen, "_complete", lambda prompt, grammar="": (compact, [], 1.0))
    gram = {"gbnf": "root ::= x", "free_slots": [], "keys": ["op"]}
    forced, total, src = gen.measure_forced("s", "u", gram, spaced, ["t"] * 30)
    assert (forced, total, src) == (0, 30, "llama_cpp_gbnf")
    # a real content change (the grammar rewrote a digit) is one intervention
    monkeypatch.setattr(gen, "_complete", lambda prompt, grammar="": (compact.replace("0.3", "0.9"), [], 1.0))
    assert gen.measure_forced("s", "u", gram, spaced, ["t"] * 30)[0] == 1


def test_diff_runs_counts_maximal_differing_runs():
    a = ["{", "op", ":", "x", ",", "y", "}"]
    assert G._diff_runs(a, list(a)) == 0
    assert G._diff_runs(a, ["{", "op", ":", "Q", "Z", ",", "y", "}"]) == 1       # one run (x -> Q Z)
    assert G._diff_runs(a, ["{", "op", ":", "Q", ",", "R", "}"]) == 2           # two separate interventions


# ---------------------------------------------------------------- teardown / one heavy model at a time
class _Proc:
    pid = 4321

    def __init__(self, exited=True):
        self._exited = exited

    def poll(self):
        return 0 if self._exited else None


def test_teardown_ok_when_process_gone_and_vram_back(monkeypatch):
    monkeypatch.setattr(G, "gpu_used_mb", lambda: 1020)
    r = G._verify_teardown(_Proc(True), 1000, 64, wait_s=1)
    assert r["ok"] and r["vram_delta_after_teardown_mb"] == 20 and r["pid_exited"]


def test_teardown_fails_when_vram_leaks_or_process_lives(monkeypatch):
    monkeypatch.setattr(G, "gpu_used_mb", lambda: 9000)
    monkeypatch.setattr(G.time, "sleep", lambda s: None)
    assert not G._verify_teardown(_Proc(True), 1000, 64, wait_s=0)["ok"]
    monkeypatch.setattr(G, "gpu_used_mb", lambda: 1000)
    assert not G._verify_teardown(_Proc(False), 1000, 64, wait_s=0)["ok"]
    monkeypatch.setattr(G, "gpu_used_mb", lambda: None)  # cannot read the GPU: cannot assert, so it fails
    assert not G._verify_teardown(_Proc(True), 1000, 64, wait_s=0)["ok"]


def test_heavy_leg_refuses_a_second_llama_server_and_a_busy_port(monkeypatch, tmp_path):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    monkeypatch.setattr(G, "_llama_server_pids", lambda: [4242])
    with pytest.raises(RuntimeError, match="another llama-server"):
        with G.heavy_leg("t", str(gguf), 8080):
            pass
    monkeypatch.setattr(G, "_llama_server_pids", lambda: [])
    monkeypatch.setattr(G, "_port_busy", lambda p: True)
    with pytest.raises(RuntimeError, match="in use"):
        with G.heavy_leg("t", str(gguf), 8080):
            pass
    monkeypatch.setattr(G, "_port_busy", lambda p: False)
    with pytest.raises(FileNotFoundError):
        with G.heavy_leg("t", str(tmp_path / "missing.gguf"), 8080):
            pass


def test_heavy_leg_raises_when_teardown_assertion_fails(monkeypatch, tmp_path):
    import contextlib
    from mule_protocol import verify_gguf

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    monkeypatch.setattr(G, "_llama_server_pids", lambda: [])
    monkeypatch.setattr(G, "_port_busy", lambda p: False)
    monkeypatch.setattr(G.time, "sleep", lambda s: None)
    seq = iter([1000, 8000])  # baseline, then loaded
    monkeypatch.setattr(G, "gpu_used_mb", lambda: next(seq, 8000))  # never drops back

    @contextlib.contextmanager
    def fake_server(g, *, mmproj="", port=0, ctx=0, on_proc=None):
        on_proc(_Proc(True))
        yield "http://127.0.0.1:1"

    monkeypatch.setattr(verify_gguf, "llama_server", fake_server)
    monkeypatch.setattr(G, "_verify_teardown", lambda proc, base, tol, wait_s=60.0: {"ok": False, "pid_exited": True,
                                                                                  "vram_after_teardown_mb": 8000,
                                                                                  "vram_delta_after_teardown_mb": 7000})
    with pytest.raises(RuntimeError, match="teardown failed"):
        with G.heavy_leg("text:8080", str(gguf), 8080):
            pass


def test_text_leg_is_torn_down_before_the_vision_leg_starts(monkeypatch, tmp_path):
    order = []
    import contextlib

    @contextlib.contextmanager
    def fake_leg(name, gguf, port, **kw):
        order.append(("start", name))
        leg = {"leg": name, "vram_baseline_mb": 1000, "ok": True}
        yield "http://x", leg
        leg.update({"ok": True, "vram_delta_after_teardown_mb": 0})
        order.append(("teardown", name))

    class _Gen(_FakeLlama):
        def __init__(self, base, **kw):
            super().__init__()

    monkeypatch.setattr(G, "heavy_leg", fake_leg)
    monkeypatch.setattr(G, "_LlamaGenerator", _Gen)
    monkeypatch.setattr(G, "select_vision_rows", lambda n, path=None: [{"messages": [{"content": json.dumps({"code": "AABB_INTERSECTION"})}]}])
    from mule_protocol import verify_gguf
    monkeypatch.setattr(verify_gguf, "_vision_gguf_predict", lambda base, **kw: (lambda row: {"code": "AABB_INTERSECTION"}))
    res = G.run_llama_stage(("mesh_mirror", "render_rig_views"), 4, db_path=tmp_path / "r.sqlite", log=False)
    assert order == [("start", "text:8080"), ("teardown", "text:8080"), ("start", "vision:8081"), ("teardown", "vision:8081")]
    assert res["ok"] and set(res["per_branch"]) == {"mesh_mirror", "render_rig_views"}
    assert res["per_branch"]["render_rig_views"]["pass_at_1"] == 1.0
    with pytest.raises(ValueError, match="unknown"):
        G.run_llama_stage(("nope",), 1, db_path=tmp_path / "r.sqlite", log=False)


# ---------------------------------------------------------------- vision leg + policy
def test_vision_leg_scores_defect_code_and_reports_not_applicable_rate(tmp_path):
    rows = [{"messages": [{"content": json.dumps({"code": c, "locus": {"entity_or_bone": "arm"}})}]} for c in
            ("AABB_INTERSECTION", "COPLANAR_Z_FIGHT", "DETACHED_HIERARCHY")]
    preds = iter([{"code": "AABB_INTERSECTION", "locus": {"entity_or_bone": "arm"}}, {"code": "VIEWPORT_BOUNDS_CLIP"}, {}])
    c = G.run_vision_leg(lambda r: next(preds), rows, db_path=tmp_path / "r.sqlite", log=True, session="s",
                         vram_sampler=lambda: 5000, vram_baseline_mb=1000)
    assert c["samples"] == 3 and c["pass_at_1"] == round(1 / 3, 4) and c["json_parse_rate"] == round(2 / 3, 4)
    assert c["top_faults"] == {"WRONG_CODE": 1, "NO_JSON": 1}
    assert c["forced_rate_source"] == "not_applicable" and c["gbnf_forced_token_rate"] == 0.0 and c["vram_delta_mb"] == 4000


def test_select_vision_rows_is_deterministic_even_and_requires_the_image(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    rows = [{"id": i, "image": str(img if i % 2 == 0 else tmp_path / "gone.png"), "messages": []} for i in range(100)]
    p = tmp_path / "v.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    a, b = G.select_vision_rows(4, p), G.select_vision_rows(4, p)
    assert a == b and len(a) == 4 and all(Path(r["image"]).is_file() for r in a)


def test_not_applicable_rate_never_cages_and_is_labelled(tmp_path):
    db = tmp_path / "r.sqlite"
    for _ in range(12):
        branch_report.record_branch_event(tool_branch="render_rig_views", ai_family="local_gemma", model_tier="q1_adapter", rung=1,
                                          pass_at_1=1.0, gbnf_forced_token_rate=0.9, forced_rate_source="not_applicable", db_path=db)
    r = branch_policy.compile_branch_policy(db_path=db, out_paths=[tmp_path / "out.json"], proposals_path=tmp_path / "p.json")["routing"]
    assert r["render_rig_views"]["mode"] == "local_locked" and r["render_rig_views"]["forced_rate_basis"] == "not_applicable"
