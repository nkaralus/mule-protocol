"""Zero-compile GGUF export: Unsloth merge (16-bit HF) -> convert_hf_to_gguf.py f16 -> pre-built llama-quantize.exe.

Never invokes CMake / llama.cpp source builds. Usage:
  python scripts/export_gguf.py <text|vision> <adapter_dir> <out_dir> <QUANT> [--hf-dir DIR]
`vision` also writes the multimodal projector next to the model as mmproj-<name>-f16.gguf (convert_hf_to_gguf.py --mmproj),
which llama.cpp needs to take images; the export fails if it cannot be produced.
--hf-dir reuses an already-merged HF checkpoint (skips model load + merge); --delete-hf removes it afterwards.
The f16 intermediate and merged HF dir are deleted in a finally block, even on error.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

QUANT_CANDIDATES = [
    r"C:\Users\Nkara\bedrock-settlement-runtime\tools\llama_vk\llama-quantize.exe",
]
CONVERT_CANDIDATES = [
    r"C:\Users\Nkara\.unsloth\llama.cpp\convert_hf_to_gguf.py",
]


def _find(env: str, cands: list[str], label: str, sibling_of: str = "") -> str:
    paths = [os.environ.get(env, "")] + cands
    if sibling_of:  # alongside a llama-server.exe on PATH
        paths.append(str(Path(shutil.which("llama-server") or "x").parent / sibling_of))
    for p in paths:
        if p and Path(p).is_file():
            return p
    raise SystemExit(f"{label} not found (set {env}); looked in: {[p for p in paths if p]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["text", "vision"])
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("quant")
    ap.add_argument("--hf-dir", default="")
    ap.add_argument("--mmproj-only", action="store_true",
                    help="vision only: write just the mmproj projector (merge + convert --mmproj); leave an existing quantized GGUF untouched")
    ap.add_argument("--delete-hf", action="store_true", help="also delete the --hf-dir checkpoint afterwards")
    a = ap.parse_args()
    if a.mmproj_only and a.kind != "vision":
        raise SystemExit("--mmproj-only needs the vision kind")

    quantize = _find("LLAMA_QUANTIZE_EXE", QUANT_CANDIDATES, "llama-quantize.exe", "llama-quantize.exe")
    convert = _find("LLAMA_CONVERT_HF", CONVERT_CANDIDATES, "convert_hf_to_gguf.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out.name

    merged_here = not a.hf_dir
    hf = Path(a.hf_dir) if a.hf_dir else out / "_hf"
    f16 = out / f"{name}-f16.gguf"
    final = out / f"{name}-{a.quant}.gguf"
    mmproj = out / f"mmproj-{name}-f16.gguf"
    ok = False
    try:
        if merged_here:
            import unsloth  # noqa: F401
            if a.kind == "vision":
                from unsloth import FastVisionModel as M
                model, tok = M.from_pretrained(a.adapter, load_in_4bit=True)
            else:
                from unsloth import FastLanguageModel as M
                model, tok = M.from_pretrained(a.adapter, max_seq_length=2048, load_in_4bit=True, dtype=None)
            model.save_pretrained_merged(str(hf), tok, save_method="merged_16bit")
            del model, tok
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
        if not a.mmproj_only:
            subprocess.run([sys.executable, convert, str(hf), "--outtype", "f16", "--outfile", str(f16)], check=True)
            subprocess.run([quantize, str(f16), str(final), a.quant], check=True)
            if not final.is_file() or final.stat().st_size < 1_000_000:
                raise SystemExit(f"quantized output missing/empty: {final}")
        if a.kind == "vision":  # vision projector from the same merged HF checkpoint, before it is deleted
            subprocess.run([sys.executable, convert, str(hf), "--mmproj", "--outtype", "f16", "--outfile", str(mmproj)], check=True)
            if not mmproj.is_file() or mmproj.stat().st_size < 1_000_000:
                raise SystemExit(f"mmproj output missing/empty: {mmproj}")
        ok = True
    finally:
        # Disk guard: the f16 intermediate and merged 16-bit HF dir are removed immediately, success or not.
        f16.unlink(missing_ok=True)
        if merged_here or a.delete_hf:
            shutil.rmtree(hf, ignore_errors=True)
        if not ok:
            if not a.mmproj_only:
                final.unlink(missing_ok=True)
            mmproj.unlink(missing_ok=True)
    if not a.mmproj_only:
        print("GGUF_EXPORTED", final, f"{final.stat().st_size/2**30:.2f} GiB")
    if a.kind == "vision":
        print("MMPROJ_EXPORTED", mmproj, f"{mmproj.stat().st_size/2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
