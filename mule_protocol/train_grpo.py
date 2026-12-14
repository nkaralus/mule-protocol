"""Round 4: Unsloth GRPO (RLVR) on top of the data/qwen-forge-v1 QLoRA adapter.

    python -m mule_protocol.train_grpo --dry-run     # dataset + holdout guard + reward wiring, no torch / GPU
    python -m mule_protocol.train_grpo               # trains in place (smelt.ps1 -TrainGRPO snapshots -prev first)

Dataset: spatial counterfactual rows of data/pure_steel_dpo_gates.jsonl. Each row supplies the mule.shop_ticket/v1 prompt, the
ShopTicket (`ticket` column) and the FAULTY rig (`model` column, the row's `rejected` geometry). Every id of
data/eval_holdout.jsonl is excluded (row id and ticket id). Codes with a positive miss rate in the latest non-vision
adapter_eval_telemetry row get a proportionally larger share (1 + 2 * miss_rate, the curriculum multiplier).
Reward: mule_protocol.reward_rlvr.verifiable_reward (0.25 bare JSON + 0.25 schema + 0.50 verified on the locus).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SPATIAL_CODES = ("COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP", "AABB_INTERSECTION", "DETACHED_HIERARCHY")
PRIORITY_CODES = ("COPLANAR_Z_FIGHT", "VIEWPORT_BOUNDS_CLIP")

# RTX 5070 (12 GB VRAM / 16 GB RAM) safe configuration
GRPO_CONFIG: Dict[str, Any] = dict(
    num_generations=4,
    max_prompt_length=1024,
    max_completion_length=512,
    beta=0.04,
    learning_rate=5e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    optim="paged_adamw_8bit",
    max_grad_norm=0.5,
)
LOW_CPU_MEM_USAGE = True
DEFAULT_MAX_SAMPLES = 256


# ---------------------------------------------------------------- dataset
def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    obj = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    return rows


def _faulty_model(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(str(row.get("rejected") or ""))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) and isinstance(obj.get("minecraft:geometry"), list) else None


def miss_rates(db_path: Optional[Path]) -> Dict[str, float]:
    """Per spatial code miss_rate of the latest non-vision adapter_eval_telemetry row ({} when unavailable)."""
    try:
        from mule_protocol.eval_adapter import latest_spatial_multipliers
        mults = latest_spatial_multipliers(db_path) if db_path else latest_spatial_multipliers()
    except Exception:
        return {}
    return {c: round(max(0.0, (float(m) - 1.0) / 2.0), 4) for c, m in mults.items()}


def build_dataset(
    gates_path: Path,
    holdout_path: Path,
    rates: Optional[Dict[str, float]] = None,
    *,
    max_samples: int = DEFAULT_MAX_SAMPLES,
    seed: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(rows, report). Each row: {"id", "prompt": [chat messages], "ticket": json str, "model": json str, "code"}."""
    from mule_protocol.export_bench import load_holdout_ids

    rates = rates or {}
    holdout = load_holdout_ids(holdout_path)
    pool: Dict[str, List[Dict[str, Any]]] = {}
    seen: Set[str] = set()
    stats = {"rows_read": 0, "excluded_holdout": 0, "skipped_non_spatial": 0, "duplicates": 0}
    for row in _load_jsonl(gates_path):
        stats["rows_read"] += 1
        code = str(row.get("error_code") or "")
        model = _faulty_model(row)
        ticket = row.get("shop_ticket") if isinstance(row.get("shop_ticket"), dict) else None
        if code not in SPATIAL_CODES or model is None or ticket is None or not row.get("prompt"):
            stats["skipped_non_spatial"] += 1
            continue
        ids = {str(row.get("id") or ""), str(ticket.get("ticket_id") or ""), "mut-" + str(ticket.get("ticket_id") or "")}
        if ids & holdout:
            stats["excluded_holdout"] += 1
            continue
        rid = str(row.get("id") or ticket.get("ticket_id"))
        if rid in seen:
            stats["duplicates"] += 1
            continue
        seen.add(rid)
        pool.setdefault(code, []).append({
            "id": rid, "code": code,
            "prompt": [{"role": "user", "content": str(row["prompt"])}],
            "ticket": json.dumps(ticket, separators=(",", ":"), ensure_ascii=False),
            "model": json.dumps(model, separators=(",", ":"), ensure_ascii=False),
        })
    rng = random.Random(seed)
    for lst in pool.values():
        lst.sort(key=lambda r: r["id"])
        rng.shuffle(lst)
    # share per code ~ curriculum weight 1 + 2 * miss_rate; positive-miss priority codes first, then the rest
    order = sorted(pool, key=lambda c: (-(rates.get(c, 0.0) > 0), -rates.get(c, 0.0), c not in PRIORITY_CODES, c))
    weights = {c: 1.0 + 2.0 * rates.get(c, 0.0) for c in order}
    total_w = sum(weights.values()) or 1.0
    cap = max(0, int(max_samples))
    picked: List[Dict[str, Any]] = []
    taken: Dict[str, int] = {}
    for c in order:
        n = min(len(pool[c]), int(round(cap * weights[c] / total_w)))
        picked.extend(pool[c][:n])
        taken[c] = n
    for c in order:  # fill any rounding / short-pool slack, priority order
        for r in pool[c][taken[c]:]:
            if len(picked) >= cap:
                break
            picked.append(r)
            taken[c] += 1
    picked = picked[:cap]
    rng.shuffle(picked)
    report = {
        **stats,
        "available_by_code": {c: len(v) for c, v in pool.items()},
        "selected": len(picked),
        "selected_by_code": {c: sum(1 for r in picked if r["code"] == c) for c in order},
        "miss_rates": {c: rates.get(c, 0.0) for c in order},
        "prioritized_codes": [c for c in order if rates.get(c, 0.0) > 0],
        "holdout_ids": len(holdout),
        "holdout_leak": sorted({r["id"] for r in picked} & holdout)[:5],
    }
    return picked, report


# ---------------------------------------------------------------- reward wiring
def reward_wiring_check(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Run verifiable_reward on garbage and on the ticket's deterministic patch, exactly as GRPOTrainer will call it."""
    from mule_protocol.reward_rlvr import verifiable_reward
    from mule_protocol.ticket import synthesize_patch_from_ticket

    if not rows:
        return {"ok": False, "reason": "no rows"}
    sample = rows[: min(8, len(rows))]
    garbage = verifiable_reward(["I cannot help.", "no json here"], ticket=[sample[0]["ticket"]] * 2, model=[sample[0]["model"]] * 2)
    patches = [synthesize_patch_from_ticket(json.loads(r["ticket"])) for r in sample]
    comps = [json.dumps(p) if p else "" for p in patches]
    scored = verifiable_reward(comps, ticket=[r["ticket"] for r in sample], model=[r["model"] for r in sample])
    return {"ok": all(v == 0.0 for v in garbage) and all(0.0 <= v <= 1.0 for v in scored), "garbage_rewards": garbage,
            "computed_patch_rewards": scored, "computed_patches": sum(1 for p in patches if p)}


def rlvr_reward(completions, **kwargs):  # TRL reward_funcs entry: dataset columns `ticket` / `model` arrive as kwargs
    from mule_protocol.reward_rlvr import verifiable_reward
    return verifiable_reward(completions, ticket=kwargs.get("ticket"), model=kwargs.get("model"))


# ---------------------------------------------------------------- training
def train(args: argparse.Namespace, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import unsloth  # noqa: F401  (must precede trl / transformers)
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    kw: Dict[str, Any] = dict(model_name=args.adapter, max_seq_length=GRPO_CONFIG["max_prompt_length"] + GRPO_CONFIG["max_completion_length"],
                              load_in_4bit=True, dtype=None)
    try:
        model, tok = FastLanguageModel.from_pretrained(**kw, low_cpu_mem_usage=LOW_CPU_MEM_USAGE)
    except TypeError:
        model, tok = FastLanguageModel.from_pretrained(**kw)
    keep = [r for r in rows if len(tok.apply_chat_template(r["prompt"], tokenize=True, add_generation_prompt=True)) <= GRPO_CONFIG["max_prompt_length"]]
    dropped = len(rows) - len(keep)
    if not keep:
        raise SystemExit("no prompt fits max_prompt_length")
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "ticket", "model")} for r in keep])
    cfg = GRPOConfig(
        output_dir=str(Path(args.adapter) / "_runs" / "grpo_rlvr"),
        num_train_epochs=1, max_steps=(args.max_steps if args.max_steps > 0 else -1),
        logging_steps=1, save_strategy="no", report_to="none", bf16=True, fp16=False,
        **GRPO_CONFIG,
    )
    GRPOTrainer(model=model, processing_class=tok, reward_funcs=[rlvr_reward], train_dataset=ds, args=cfg).train()
    model.save_pretrained(args.adapter)
    tok.save_pretrained(args.adapter)
    return {"trained_rows": len(keep), "dropped_too_long": dropped, "adapter": args.adapter}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Round 4 GRPO (RLVR) on the qwen-forge-v1 adapter.")
    ap.add_argument("--adapter", default="data/qwen-forge-v1")
    ap.add_argument("--gates", default="")
    ap.add_argument("--holdout", default="")
    ap.add_argument("--db", default="")
    ap.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="validate dataset, holdout exclusion and reward wiring; no torch / GPU")
    args = ap.parse_args(argv)

    gates = Path(args.gates) if args.gates else REPO_ROOT / "data" / "pure_steel_dpo_gates.jsonl"
    holdout = Path(args.holdout) if args.holdout else REPO_ROOT / "data" / "eval_holdout.jsonl"
    db = Path(args.db) if args.db else None
    rows, report = build_dataset(gates, holdout, miss_rates(db) if (db is None or db.is_file()) else {}, max_samples=args.max_samples)
    wiring = reward_wiring_check(rows)
    out: Dict[str, Any] = {"ok": bool(rows) and wiring["ok"] and not report["holdout_leak"], "dry_run": bool(args.dry_run),
                           "dataset": report, "reward_wiring": wiring, "config": {**GRPO_CONFIG, "low_cpu_mem_usage": LOW_CPU_MEM_USAGE}}
    if not out["ok"]:
        print(json.dumps(out, indent=2))
        return 3
    if args.dry_run:
        print(json.dumps(out, indent=2))
        return 0
    if not Path(args.adapter).is_dir():
        print(json.dumps({**out, "ok": False, "error": f"adapter not found: {args.adapter}"}, indent=2))
        return 3
    out["train"] = train(args, rows)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
