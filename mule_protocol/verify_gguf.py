"""GGUF vs HF-adapter parity (`python -m mule_protocol.eval_adapter --verify-gguf <file.gguf> [--mode text|vision]`).

The same rows go through the HF 4-bit adapter (Unsloth) and through the GGUF served by a pre-built llama-server
(greedy, one model on the GPU at a time). Both outputs are graded by the repo's own scorers, so the verdict is
row-for-row comparable. One `adapter_eval_telemetry` row per GGUF is written (eval_mode gguf_parity_text / gguf_parity_vision;
prod_adapter = the HF adapter, cand_adapter = gguf:<file>, delta_vs_prod = GGUF - HF). Parity = the GGUF loses no more than
one holdout row (capped at 0.10) of Pass@1 (text) / defect-code accuracy (vision) against HF.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from mule_protocol import eval_adapter as E

LLAMA_SERVER_CANDIDATES = [r"C:\Users\Nkara\bedrock-settlement-runtime\tools\llama_vk\llama-server.exe"]


def _server_exe() -> str:
    for p in [os.environ.get("LLAMA_SERVER_EXE", "")] + LLAMA_SERVER_CANDIDATES:
        if p and Path(p).is_file():
            return p
    raise SystemExit("llama-server.exe not found (set LLAMA_SERVER_EXE)")


@contextmanager
def llama_server(gguf: str, *, mmproj: str = "", port: int = 8090, ctx: int = 4096, on_proc: Optional[Callable[[Any], None]] = None):
    """Start llama-server on a private port and always terminate the process this function started.
    `on_proc` receives the Popen handle right after launch (callers that assert teardown need its pid)."""
    cmd = [_server_exe(), "-m", str(gguf), "-ngl", "99", "-c", str(ctx), "--port", str(port), "--host", "127.0.0.1"]
    if mmproj:
        cmd += ["--mmproj", str(mmproj)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if on_proc is not None:
        on_proc(proc)
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({proc.returncode})")
            try:
                if json.load(urllib.request.urlopen(base + "/health", timeout=2)).get("status") == "ok":
                    break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("llama-server did not become healthy")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def _post(url: str, body: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def _text_prompt(row: Dict[str, Any]) -> str:
    if "qwen_chatml" in row:
        return E._chatml_prompt(row)
    return f"<|im_start|>user\n{row.get('prompt', '')}<|im_end|>\n<|im_start|>assistant\n"


def _tolerance(n: int) -> float:
    """One row of slack, but never more than 0.10: a tiny holdout must not excuse a total miss."""
    return min(0.10, 1.0 / max(1, n))


def compare_text(
    holdout: List[Dict[str, Any]], canary: List[Dict[str, Any]],
    hf_gen: Callable[[Dict[str, Any]], str], gguf_gen: Callable[[Dict[str, Any]], str], validator: Any = None,
) -> Dict[str, Any]:
    """Pure comparison: per-row outputs from both backends graded by score_text_generation."""
    out: Dict[str, Any] = {}
    texts = {"hf": {}, "gguf": {}}
    for name, gen in (("hf", hf_gen), ("gguf", gguf_gen)):
        for r in holdout + canary:
            texts[name][id(r)] = gen(r)
    ok = {n: {k: bool(E.score_text_generation(r, texts[n][k], validator)["ok"]) for r in holdout + canary for k in [id(r)]}
          for n in texts}
    for n in texts:
        pred = lambda _l, r, n=n: ok[n][id(r)]  # noqa: E731
        full = E._score_rows(holdout, n, pred)
        out[n] = {"scores": {k: v for k, v in full.items() if k != "spatial"}, "spatial": full["spatial"],
                  "canary": (sum(ok[n][id(r)] for r in canary) / len(canary)) if canary else None}
    rows = holdout + canary
    out["row_agreement"] = round(sum(ok["hf"][id(r)] == ok["gguf"][id(r)] for r in rows) / max(1, len(rows)), 4)
    out["text_identical"] = round(sum(texts["hf"][id(r)].strip() == texts["gguf"][id(r)].strip() for r in rows) / max(1, len(rows)), 4)
    out["hf_overall"] = out["hf"]["scores"]["overall"]
    out["gguf_overall"] = out["gguf"]["scores"]["overall"]
    out["delta"] = round(out["gguf_overall"] - out["hf_overall"], 4)
    tol = _tolerance(len(holdout))
    out["tolerance"] = round(tol, 4)
    out["parity"] = out["delta"] >= -tol - 1e-9
    return out


def compare_vision(
    rows: List[Dict[str, Any]], hf_pred: Callable[[Dict[str, Any]], Dict[str, Any]],
    gguf_pred: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Dict[str, Any]:
    hf = E.evaluate_vision_inspector(rows, predict_fn=hf_pred)
    gg = E.evaluate_vision_inspector(rows, predict_fn=gguf_pred)
    tol = _tolerance(hf["holdout_count"])
    delta = round(gg["defect_code_accuracy"] - hf["defect_code_accuracy"], 4)
    return {"hf": hf, "gguf": gg, "delta": delta, "tolerance": round(tol, 4), "parity": delta >= -tol - 1e-9}


def _log(db: Optional[Path], *, adapter: str, gguf: str, mode: str, overall: float, delta: float, parity: bool,
         spatial: Dict[str, Any], layers: Dict[str, Any], **kw: Any) -> None:
    E.record_eval_telemetry(prod_adapter=adapter, cand_adapter=f"gguf:{Path(gguf).name}", overall_pass_at_1=overall,
                            delta_vs_prod=delta, approved=parity, spatial_scores=spatial, layer_scores=layers,
                            eval_mode=mode, db_path=db or E.RAG2_DB_PATH, **kw)


def verify_text(gguf: str, adapter: str, *, db: Optional[Path] = None, port: int = 8090, max_new_tokens: int = 1024) -> Dict[str, Any]:
    from mule.validator import MuleValidator

    root = E.REPO_ROOT / "data"
    holdout = E.build_stratified_holdout(root / "pure_steel_sft.jsonl", root / "eval_holdout.jsonl")
    cpath = root / "canary_bench.jsonl"
    canary = [json.loads(l) for l in cpath.read_text(encoding="utf-8").splitlines() if l.strip()] if cpath.is_file() else []
    rows = holdout + canary
    hf_texts: Dict[int, str] = {}
    runner = E.TextAdapterRunner(adapter, "", max_new_tokens=max_new_tokens)
    try:
        for r in rows:
            prompt = _text_prompt(r) if "qwen_chatml" in r else runner.tok.apply_chat_template(
                [{"role": "user", "content": str(r.get("prompt", ""))}], tokenize=False, add_generation_prompt=True)
            hf_texts[id(r)] = runner._generate(prompt)
    finally:
        runner.close()
    gg_texts: Dict[int, str] = {}
    with llama_server(gguf, port=port) as base:
        for r in rows:
            gg_texts[id(r)] = _post(base + "/completion", {"prompt": _text_prompt(r), "n_predict": max_new_tokens,
                                                           "temperature": 0, "top_k": 1})["content"]
    res = compare_text(holdout, canary, lambda r: hf_texts[id(r)], lambda r: gg_texts[id(r)], MuleValidator())
    cd = (round(res["gguf"]["canary"] - res["hf"]["canary"], 6)
          if res["gguf"]["canary"] is not None and res["hf"]["canary"] is not None else None)
    _log(db, adapter=adapter, gguf=gguf, mode="gguf_parity_text", overall=res["gguf_overall"], delta=res["delta"],
         parity=res["parity"], spatial=res["gguf"]["spatial"],
         layers={**res["gguf"]["scores"], "hf_overall": res["hf_overall"], "row_agreement": res["row_agreement"]}, canary_delta=cd)
    return res


_DEFAULT_GRAMMAR = object()


def canonical_vision_grammar() -> str:
    """GBNF closing `code` over eval_adapter.VISION_ENUM_CODES (constrain.vision_response_gbnf)."""
    from mule_protocol.constrain import vision_response_gbnf
    return vision_response_gbnf(E.VISION_ENUM_CODES)


def _vision_gguf_predict(base: str, max_tokens: int = 200, grammar: Any = _DEFAULT_GRAMMAR) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Every vision call is grammar-constrained to the canonical defect_code enum unless `grammar` is given: pass a GBNF
    string to override it, or None / "" to switch it off (diagnosing OUT_OF_ENUM)."""
    if grammar is _DEFAULT_GRAMMAR:
        grammar = canonical_vision_grammar()

    def pred(row: Dict[str, Any]) -> Dict[str, Any]:
        spec = row.get("neutral_spec") or E._neutral_spec_from_row(row)
        blind = E.build_blind_vision_prompt(str(row["image"]), spec, row.get("legend"), row.get("view") or "sheet")
        b64 = base64.b64encode(Path(blind["image"]).read_bytes()).decode()
        msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                                            {"type": "text", "text": E.vision_prompt_text(blind)}]}]
        body = {"messages": msg, "temperature": 0, "top_k": 1, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}}  # HF path prompts without thinking
        if grammar:  # closed code enum (constrain.vision_response_gbnf); on by default
            body["grammar"] = grammar
        raw = _post(base + "/v1/chat/completions", body)
        return E.parse_vision_response(raw["choices"][0]["message"]["content"])[0]
    return pred


def verify_vision(gguf: str, mmproj: str, adapter: str, *, db: Optional[Path] = None, port: int = 8090) -> Dict[str, Any]:
    vpath = E.REPO_ROOT / "data" / "pure_steel_vision_sft.jsonl"
    rows = [json.loads(l) for l in vpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    k = max(1, int(round(len(rows) * 0.15)))
    hold = rows[-k:]
    hf_preds: Dict[int, Dict[str, Any]] = {}
    runner = E.VisionAdapterRunner(adapter)
    try:
        for r in hold:
            hf_preds[id(r)] = runner.predict(r, adapter=True)
        hf_parse = runner.stats[True]["ok"] / max(1, runner.stats[True]["n"])
    finally:
        runner.close()
    with llama_server(gguf, mmproj=mmproj, port=port, ctx=8192) as base:
        gp = _vision_gguf_predict(base)
        gg_preds = {id(r): gp(r) for r in hold}
    res = compare_vision(hold, lambda r: hf_preds[id(r)], lambda r: gg_preds[id(r)])
    res["hf_json_parse_rate"] = round(hf_parse, 4)
    res["gguf_json_parse_rate"] = round(sum(1 for p in gg_preds.values() if p) / max(1, len(gg_preds)), 4)
    g = res["gguf"]
    _log(db, adapter=adapter, gguf=gguf, mode="gguf_parity_vision", overall=g["defect_code_accuracy"], delta=res["delta"],
         parity=res["parity"], spatial={}, layers={"hf_defect_code_accuracy": res["hf"]["defect_code_accuracy"]},
         json_parse_rate=res["gguf_json_parse_rate"], defect_code_accuracy=g["defect_code_accuracy"],
         entity_or_bone_accuracy=g["entity_or_bone_accuracy"])
    return res
