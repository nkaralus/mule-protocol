"""Round 4 GRPO: train_grpo --dry-run (dataset filter, holdout exclusion, reward wiring) and the smelt.ps1 guards."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule_protocol import mutate_spatial, reward_rlvr, train_grpo
from tests.test_mutate_spatial_and_telemetry import _golden_entity_geo

REPO = Path(__file__).resolve().parent.parent


def _gates(tmp: Path):
    pairs = mutate_spatial.generate_mutations_for_geo(_golden_entity_geo(), target_file="d.geo.json")
    pairs.append({"id": "mut-pbr", "prompt": "p", "chosen": "{}", "rejected": json.dumps({"format_version": "1.21.30"}),
                  "error_code": "PBR_MISSING_COLOR", "shop_ticket": {"ticket_id": "pbr"}})
    pairs.append({"id": "real-1", "prompt": "p", "chosen": "{}", "rejected": json.dumps({"fault": {"code": "H_PARAM"}}),
                  "error_code": "H_PARAM", "shop_ticket": {"ticket_id": "r1"}})
    path = tmp / "gates.jsonl"
    path.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    return path, pairs


def _db(tmp: Path, coplanar_miss: float) -> Path:
    db = tmp / "t.sqlite"
    conn = ensure_rag2_db(db)
    conn.execute("INSERT INTO adapter_eval_telemetry (evaluated_at, prod_adapter, cand_adapter, overall_pass_at_1, delta_vs_prod,"
                 " approved, coplanar_z_fight_miss_rate, eval_mode) VALUES ('t','p','c',0,0,0,?,'real')", (coplanar_miss,))
    conn.commit()
    conn.close()
    return db


def _run(capsys, *argv):
    rc = train_grpo.main(list(argv))
    return rc, json.loads(capsys.readouterr().out)


def test_dry_run_filters_spatial_rows_and_excludes_every_holdout_id(tmp_path: Path, capsys) -> None:
    gates, pairs = _gates(tmp_path)
    spatial = [p for p in pairs if p["error_code"] in train_grpo.SPATIAL_CODES]
    by_id = spatial[0]["id"]
    by_ticket = spatial[1]["shop_ticket"]["ticket_id"]
    hold = tmp_path / "holdout.jsonl"
    hold.write_text("\n".join(json.dumps({"id": i}) for i in (by_id, by_ticket, "pure-xyz")) + "\n", encoding="utf-8")
    rc, out = _run(capsys, "--dry-run", "--gates", str(gates), "--holdout", str(hold), "--db", str(_db(tmp_path, 0.0)), "--max-samples", "1000")
    d = out["dataset"]
    assert rc == 0 and out["ok"] and out["dry_run"]
    assert d["excluded_holdout"] == 2 and d["holdout_leak"] == [] and d["holdout_ids"] == 3
    assert d["skipped_non_spatial"] == len(pairs) - len(spatial)  # PBR / kinematic / molang / real rows are not spatial rigs
    assert d["selected"] == len(spatial) - 2
    assert "unsloth" not in sys.modules and "trl" not in sys.modules  # dry run never needs the GPU stack


def test_priority_codes_with_positive_miss_rate_get_the_larger_share(tmp_path: Path, capsys) -> None:
    gates, _ = _gates(tmp_path)
    hold = tmp_path / "none.jsonl"
    _, flat = _run(capsys, "--dry-run", "--gates", str(gates), "--holdout", str(hold), "--db", str(_db(tmp_path, 0.0)), "--max-samples", "20")
    (tmp_path / "t.sqlite").unlink()
    _, hot = _run(capsys, "--dry-run", "--gates", str(gates), "--holdout", str(hold), "--db", str(_db(tmp_path, 1.0)), "--max-samples", "20")
    assert hot["dataset"]["prioritized_codes"] == ["COPLANAR_Z_FIGHT"] and flat["dataset"]["prioritized_codes"] == []
    assert hot["dataset"]["selected"] == 20 == flat["dataset"]["selected"]
    assert hot["dataset"]["selected_by_code"]["COPLANAR_Z_FIGHT"] > flat["dataset"]["selected_by_code"]["COPLANAR_Z_FIGHT"]


def test_dataset_columns_and_reward_wiring(tmp_path: Path) -> None:
    gates, _ = _gates(tmp_path)
    rows, report = train_grpo.build_dataset(gates, tmp_path / "none.jsonl", {}, max_samples=50)
    r = rows[0]
    assert set(r) >= {"prompt", "ticket", "model", "code", "id"} and r["prompt"][0]["role"] == "user"
    assert "minecraft:geometry" in json.loads(r["model"]) and json.loads(r["ticket"])["fault"]["code"] == r["code"]
    # the TRL entry point scores completions with the dataset columns it receives as kwargs
    scores = train_grpo.rlvr_reward(["nope", "{}"], ticket=[r["ticket"]] * 2, model=[r["model"]] * 2, prompts=["p", "p"])
    assert scores == [0.0, 0.25]
    z = next(x for x in rows if x["code"] == "COPLANAR_Z_FIGHT")
    good = json.dumps({"action": "patch_rig", "op": "offset_coplanar_face", "target": "head", "code": "COPLANAR_Z_FIGHT", "delta": [0.0, 0.0, 0.05]})
    bone = json.loads(z["ticket"])["locus"]["entity_or_bone"]
    good = good.replace('"head"', json.dumps(bone))
    assert reward_rlvr.verifiable_reward([good], ticket=[z["ticket"]], model=[z["model"]])[0] >= 0.5
    assert train_grpo.reward_wiring_check(rows)["ok"] is True
    assert report["selected"] == len(rows) <= 50


def test_empty_dataset_fails_closed(tmp_path: Path, capsys) -> None:
    empty = tmp_path / "g.jsonl"
    empty.write_text("", encoding="utf-8")
    rc, out = _run(capsys, "--dry-run", "--gates", str(empty), "--holdout", str(tmp_path / "h.jsonl"), "--db", str(_db(tmp_path, 0.0)))
    assert rc == 3 and out["ok"] is False


def test_rtx5070_safe_config() -> None:
    c = train_grpo.GRPO_CONFIG
    assert (c["num_generations"], c["max_prompt_length"], c["max_completion_length"], c["beta"], c["learning_rate"]) == (4, 1024, 512, 0.04, 5e-6)
    assert (c["per_device_train_batch_size"], c["gradient_accumulation_steps"], c["optim"]) == (1, 4, "paged_adamw_8bit")
    assert c["per_device_train_batch_size"] * c["gradient_accumulation_steps"] % c["num_generations"] == 0  # GRPO group divisibility
    assert train_grpo.LOW_CPU_MEM_USAGE is True
    src = (REPO / "mule_protocol" / "train_grpo.py").read_text(encoding="utf-8")
    assert "GRPOTrainer" in src and "GRPOConfig" in src and "reward_funcs=[rlvr_reward]" in src and "low_cpu_mem_usage" in src


def test_smelt_train_grpo_flow() -> None:
    t = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")
    assert "[switch]$TrainGRPO" in t and "[switch]$ForceStageB" in t
    block = t[t.index("    if ($TrainGRPO) {"):t.index("Running Tier 2 Smelter")]
    order = [block.index(x) for x in ('Save-PrevSnapshot "qwen"', "mule_protocol.train_grpo", "mule_protocol.eval_adapter",
                                      "export_gguf.py text", "Set-ActiveModel", "index_rag2_topology.py")]
    assert order == sorted(order)                                   # snapshot -> train -> eval -> GGUF -> promote -> re-index
    assert "Q4_K_M" in block and "--prod current_prod_adapter" in block
    assert "$TrainGRPO -and ($TrainQLoRA -or $EvalOnly)" in t and "if ($TrainGRPO) { $SkipStageB = $true }" in t
    assert "Restarting RAG 2 server on 127.0.0.1:8768" in t        # finally block restarts it after the early return


def test_smelt_auto_skips_a_promoted_stage_b_unless_forced() -> None:
    t = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")
    assert ".gemma_inspector.promoted" in t
    assert "if ($StageBPromoted -and -not $ForceStageB -and -not $SkipStageB) {" in t and "$SkipStageB = $true" in t
    # every Stage B action is already keyed on $SkipStageB, so the automatic skip covers them all
    assert 'if (-not $SkipStageB) { Save-PrevSnapshot "gemma_inspector"' in t
    assert "(-not $SkipStageB) -and ($stageBApproved -or $ForceExportGguf)" in t and "-and -not $SkipStageB" in t
    assert 'if ($SkipStageB) { Write-Host "[Stage B] skipped' in t and "if (-not $SkipStageB) {\n            Write-Host \"[EvalOnly] Stage B" in t.replace("\r\n", "\n")
