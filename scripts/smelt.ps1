<#
.SYNOPSIS
  Sequential Dual-Model Overnight Foundry Orchestrator (Forge Mode <-> Smelt Mode).
.DESCRIPTION
  1. Stops active RAG 2 / MCP / llama-server processes to free 16 GB System RAM.
  2. Runs `python -m mule_protocol.smelt --replay`, `export_bench`, and `mutate_spatial --engine bedrock --render-som`.
  3. Optionally (`-TrainQLoRA`) executes two isolated sequential training stages with full VRAM cleanup between them:
     - Stage A: Qwen 2.5 Coder 9B/14B (`data/qwen-forge-v1`): Phase 1 SFT -> Phase 2 Syntax DPO (beta=0.1) -> Phase 3 Spatial/Gate DPO (beta=0.2) -> optional Phase 4 GRPO -> `eval_adapter.py`.
     - Stage B: Gemma 4 E4B (`data/gemma4-inspector-v1`): Unsloth Vision 4-bit QLoRA (2 epochs, lr=1e-4) on `data/pure_steel_vision_sft.jsonl` -> `eval_adapter.py --mode vision`.
  4. Re-indexes RAG 2 (`tools/index_rag2_topology.py`) and restarts `rag2_server.py` in Forge Mode.
.PARAMETER MaxSteps
  When > 0, caps every trainer (Stage A SFT/DPO, optional GRPO, Stage B vision) at that many steps: a pre-flight smoke check. GGUF export is skipped.
.PARAMETER ExportGguf
  After eval_adapter promotes an adapter, export it to Q4_K_M + Q8_0 GGUF under models\gguf\ (default true; skipped when MaxSteps > 0).
#>
param(
    [switch]$TrainQLoRA,
    [switch]$EnableGrpo,
    [ValidateSet("qwen2.5-coder", "gemma4")]
    [string]$Model = "qwen2.5-coder",
    [switch]$IncludeThought,
    [bool]$RestartRag2 = $true,
    [int]$MaxSteps = 0,
    [bool]$ExportGguf = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PyExe = "C:\Users\Nkara\bedrock-forge-2\.venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = "python"
}
# Training / eval interpreter: dedicated CUDA + Unsloth venv (torch cu128, unsloth, trl, datasets, peft, bitsandbytes).
$TrainPy = Join-Path $RepoRoot ".venv-train\Scripts\python.exe"
if ($TrainQLoRA -and -not (Test-Path $TrainPy)) {
    throw "Training venv missing: $TrainPy (create it with CUDA torch + unsloth + trl + datasets)"
}

Write-Host "[Smelt Mode] Stopping active RAG 2 / MCP / llama-server processes to free 16 GB System RAM..." -ForegroundColor Cyan
Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='llama-server.exe'" | Where-Object {
    $_.CommandLine -match "rag2_server\.py|rag_server\.py|bedrock_forge_2\.server|llama-server"
} | ForEach-Object {
    Write-Host "  Stopping PID $($_.ProcessId): $($_.Name)"
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

Push-Location $RepoRoot
try {
    Write-Host "[Smelt Mode] Running Tier 2 Smelter + Offline Replay Crucible..." -ForegroundColor Cyan
    & $PyExe -m mule_protocol.smelt --replay
    if ($LASTEXITCODE -ne 0) { throw "mule_protocol.smelt failed ($LASTEXITCODE)" }

    Write-Host "[Smelt Mode] Running Bedrock Counterfactual Spatial Mutator (--render-som)..." -ForegroundColor Cyan
    & $PyExe -m mule_protocol.mutate_spatial --engine bedrock --render-som
    if ($LASTEXITCODE -ne 0) { throw "mule_protocol.mutate_spatial failed ($LASTEXITCODE)" }

    Write-Host "[Smelt Mode] Exporting SFT, Two-Tier DPO, & 2x2 SoM Vision datasets..." -ForegroundColor Cyan
    $exportArgs = @("-m", "mule_protocol.export_bench")
    if ($IncludeThought) { $exportArgs += "--include-thought" }
    & $PyExe @exportArgs
    if ($LASTEXITCODE -ne 0) { throw "mule_protocol.export_bench failed ($LASTEXITCODE)" }

    if ($TrainQLoRA) {
        # Python training code lives in single-quoted here-strings: no PowerShell interpolation, and NO double
        # quotes inside (PS 5.1 strips them when passing -c). Parameters travel through environment variables.
        $env:MULE_MAX_STEPS = "$MaxSteps"
        $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
        $env:TOKENIZERS_PARALLELISM = "false"
        $env:PYTHONUNBUFFERED = "1"
        if ($MaxSteps -gt 0) {
            Write-Host "[Smelt Mode] PRE-FLIGHT: every trainer capped at max_steps=$MaxSteps; GGUF export skipped." -ForegroundColor Magenta
            $ExportGguf = $false
        }

        function Show-GpuMemory([string]$Tag) {
            $m = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>$null
            Write-Host "  [GPU] $Tag : $m" -ForegroundColor DarkGray
        }
        function Wait-GpuRelease([int]$BelowMiB = 1500) {
            for ($i = 0; $i -lt 30; $i++) {
                $used = [int](& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
                if ($used -lt $BelowMiB) { return }
                Start-Sleep -Seconds 2
            }
            Write-Warning "GPU still holds more than $BelowMiB MiB after 60 s; continuing."
        }

        $gpuFree = @'
def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()
'@

        Show-GpuMemory "before Stage A"
        Write-Host "[Stage A] Launching Qwen 2.5 Coder 4-bit QLoRA (qwen-forge-v1)..." -ForegroundColor Yellow
        $stageACode = @'
import gc, os
import unsloth  # must be imported before trl / transformers
from unsloth import FastLanguageModel
import torch
from pathlib import Path
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
'@ + "`n" + $gpuFree + "`n" + @'

OUT = 'data/qwen-forge-v1'
SEQ = 2048
MAX_STEPS = int(os.environ.get('MULE_MAX_STEPS', '0'))
MS = MAX_STEPS if MAX_STEPS > 0 else -1

def drop_ref(m):
    # trl adds a 'ref' LoRA adapter per DPOTrainer when ref_model=None; remove it so the next phase can add its own.
    try:
        if 'ref' in getattr(m, 'peft_config', {}):
            m.set_adapter('default')
            m.delete_adapter('ref')
    except Exception as e:
        print('drop_ref warning:', e)

def has_rows(p):
    return Path(p).is_file() and Path(p).stat().st_size > 0

def common(**kw):
    base = dict(per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
                max_steps=MS, bf16=True, fp16=False, logging_steps=1, save_strategy='no', report_to='none',
                max_length=SEQ, seed=3407)
    base.update(kw)
    return base

model, tokenizer = FastLanguageModel.from_pretrained(model_name='unsloth/Qwen2.5-Coder-14B-Instruct-bnb-4bit', max_seq_length=SEQ, load_in_4bit=True, dtype=None)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0, bias='none',
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    use_gradient_checkpointing='unsloth', random_state=3407)

if has_rows('data/pure_steel_sft.jsonl'):
    ds = load_dataset('json', data_files='data/pure_steel_sft.jsonl', split='train').select_columns(['qwen_chatml'])
    SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=SFTConfig(
        output_dir=OUT + '/_runs/sft', dataset_text_field='qwen_chatml', num_train_epochs=1, learning_rate=2e-4, **common())).train()
    free_gpu()

if has_rows('data/pure_steel_dpo_syntax.jsonl'):
    ds = load_dataset('json', data_files='data/pure_steel_dpo_syntax.jsonl', split='train').select_columns(['prompt', 'chosen', 'rejected'])
    tr = DPOTrainer(model=model, ref_model=None, processing_class=tokenizer, train_dataset=ds, args=DPOConfig(
        output_dir=OUT + '/_runs/dpo_syntax', beta=0.1, num_train_epochs=1, learning_rate=5e-5, **common()))
    tr.train()
    del tr
    drop_ref(model)
    free_gpu()

if has_rows('data/pure_steel_dpo_gates.jsonl'):
    ds = load_dataset('json', data_files='data/pure_steel_dpo_gates.jsonl', split='train').select_columns(['prompt', 'chosen', 'rejected'])
    tr = DPOTrainer(model=model, ref_model=None, processing_class=tokenizer, train_dataset=ds, args=DPOConfig(
        output_dir=OUT + '/_runs/dpo_gates', beta=0.2, num_train_epochs=2, learning_rate=3e-5, **common()))
    tr.train()
    del tr
    drop_ref(model)
    free_gpu()

model.save_pretrained(OUT)
tokenizer.save_pretrained(OUT)
print('STAGE_A_SAVED', OUT)
del model, tokenizer
free_gpu()
'@
        & $TrainPy -c $stageACode
        if ($LASTEXITCODE -ne 0) { throw "Stage A QLoRA failed ($LASTEXITCODE)" }
        Wait-GpuRelease
        Show-GpuMemory "after Stage A"

        if ($EnableGrpo) {
            Write-Host "[Stage A - Phase 4] Launching Unsloth GRPO (num_generations=4)..." -ForegroundColor Yellow
            $grpoCode = @'
import gc, os
import unsloth
from unsloth import FastLanguageModel
import torch
from difflib import SequenceMatcher
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from mule.validator import MuleValidator
'@ + "`n" + $gpuFree + "`n" + @'

MAX_STEPS = int(os.environ.get('MULE_MAX_STEPS', '0'))
mv = MuleValidator()

def verifiable_reward(completions, **kwargs):
    rewards = []
    refs = kwargs.get('chosen', [])
    for idx, comp in enumerate(completions):
        text = comp if isinstance(comp, str) else str(comp[0].get('content', ''))
        ok, _, _ = mv.validate_raw(text.strip())
        r = 1.0 if ok else -1.0
        if ok and idx < len(refs) and SequenceMatcher(None, text.strip(), str(refs[idx])).ratio() >= 0.7:
            r += 0.25
        rewards.append(r)
    return rewards

model, tokenizer = FastLanguageModel.from_pretrained(model_name='data/qwen-forge-v1', max_seq_length=2048, load_in_4bit=True, dtype=None)
ds = load_dataset('json', data_files='data/pure_steel_dpo_gates.jsonl', split='train').select_columns(['prompt', 'chosen'])
GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=[verifiable_reward], train_dataset=ds, args=GRPOConfig(
    output_dir='data/qwen-forge-v1/_runs/grpo', num_generations=4, max_completion_length=512, per_device_train_batch_size=1,
    gradient_accumulation_steps=8, optim='paged_adamw_8bit', num_train_epochs=1, learning_rate=1e-5, bf16=True, fp16=False,
    max_steps=(MAX_STEPS if MAX_STEPS > 0 else -1), logging_steps=1, save_strategy='no', report_to='none')).train()
model.save_pretrained('data/qwen-forge-v1')
tokenizer.save_pretrained('data/qwen-forge-v1')
del model, tokenizer
free_gpu()
'@
            & $TrainPy -c $grpoCode
            if ($LASTEXITCODE -ne 0) { throw "Phase 4 GRPO failed ($LASTEXITCODE)" }
            Wait-GpuRelease
        }

        Write-Host "[Stage A Eval] Running eval_adapter.py (holdout +2.0% gain, canary <= 1.5% regression)..." -ForegroundColor Cyan
        & $TrainPy -m mule_protocol.eval_adapter --prod current_prod_adapter --cand data/qwen-forge-v1
        $evalA = $LASTEXITCODE
        if ($evalA -eq 0) { $stageAApproved = $true }
        elseif ($evalA -eq 2) { Write-Warning "Stage A adapter NOT promoted by eval_adapter (exit 2); continuing to Stage B, skipping Stage A GGUF export." }
        else { throw "eval_adapter crashed for Stage A ($evalA)" }

        # Hard reset between stages: Stage B starts in a fresh interpreter with an empty GPU.
        [System.GC]::Collect()
        Wait-GpuRelease
        Show-GpuMemory "between stages"

        Write-Host "[Stage B] Launching Gemma 4 E4B Vision Inspector QLoRA (gemma4-inspector-v1)..." -ForegroundColor Yellow
        $stageBCode = @'
import gc, json, os
import unsloth
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
import torch
from pathlib import Path
from PIL import Image
from trl import SFTConfig, SFTTrainer
'@ + "`n" + $gpuFree + "`n" + @'

OUT = 'data/gemma4-inspector-v1'
MAX_STEPS = int(os.environ.get('MULE_MAX_STEPS', '0'))
src = Path('data/pure_steel_vision_sft.jsonl')
if src.is_file() and src.stat().st_size > 0:
    rows = [json.loads(l) for l in src.read_text(encoding='utf-8').splitlines() if l.strip()]
    k = max(1, int(round(len(rows) * 0.15)))   # same 15% tail eval_adapter holds out; never train on it
    train_rows = rows[:-k] if len(rows) > k else rows
    convs = []
    for r in train_rows:
        if not os.path.isfile(r['image']):
            continue
        img = Image.open(r['image']).convert('RGB')
        user = [m for m in r['messages'] if m['role'] == 'user'][0]['content']
        ans = [m for m in r['messages'] if m['role'] == 'assistant'][-1]['content']
        convs.append({'messages': [
            {'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': user}]},
            {'role': 'assistant', 'content': [{'type': 'text', 'text': ans}]}]})
    print('STAGE_B_ROWS', len(convs), 'of', len(rows), 'held out', len(rows) - len(train_rows))
    model, tokenizer = FastVisionModel.from_pretrained('unsloth/gemma-4-E4B-it-bnb-4bit', load_in_4bit=True, use_gradient_checkpointing='unsloth')
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers=True, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True, r=16, lora_alpha=32, lora_dropout=0, bias='none',
        random_state=3407, use_gradient_checkpointing='unsloth')
    FastVisionModel.for_training(model)
    SFTTrainer(model=model, processing_class=tokenizer, data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=convs, args=SFTConfig(
            output_dir=OUT + '/_runs/vision', per_device_train_batch_size=1, gradient_accumulation_steps=8,
            optim='paged_adamw_8bit', num_train_epochs=2, max_steps=(MAX_STEPS if MAX_STEPS > 0 else -1),
            learning_rate=1e-4, bf16=True, fp16=False, logging_steps=1, save_strategy='no', report_to='none',
            remove_unused_columns=False, dataset_text_field='', dataset_kwargs={'skip_prepare_dataset': True},
            max_length=2048, seed=3407)).train()
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    print('STAGE_B_SAVED', OUT)
    del model, tokenizer
    free_gpu()
'@
        & $TrainPy -c $stageBCode
        if ($LASTEXITCODE -ne 0) { throw "Stage B Vision QLoRA failed ($LASTEXITCODE)" }
        Wait-GpuRelease
        Show-GpuMemory "after Stage B"

        Write-Host "[Stage B Eval] Running eval_adapter.py --mode vision..." -ForegroundColor Cyan
        & $TrainPy -m mule_protocol.eval_adapter --mode vision --vision-path data/pure_steel_vision_sft.jsonl
        if ($LASTEXITCODE -ne 0) { throw "Stage B Vision eval failed ($LASTEXITCODE)" }
        $stageBApproved = $true

        if ($ExportGguf) {
            $ggufRoot = Join-Path $RepoRoot "models\gguf"
            New-Item -ItemType Directory -Force $ggufRoot | Out-Null
            $ggufCode = @'
import sys
import unsloth
kind, adapter, out = sys.argv[1], sys.argv[2], sys.argv[3]
if kind == 'vision':
    from unsloth import FastVisionModel as M
    model, tok = M.from_pretrained(adapter, load_in_4bit=True)
else:
    from unsloth import FastLanguageModel as M
    model, tok = M.from_pretrained(adapter, max_seq_length=2048, load_in_4bit=True, dtype=None)
model.save_pretrained_gguf(out, tok, quantization_method=['q4_k_m', 'q8_0'])
print('GGUF_EXPORTED', out)
'@
            foreach ($job in @(
                @{ Ok = $stageAApproved; Kind = "text";   Dir = "data/qwen-forge-v1";       Out = "models/gguf/qwen-forge-v1" },
                @{ Ok = $stageBApproved; Kind = "vision"; Dir = "data/gemma4-inspector-v1"; Out = "models/gguf/gemma4-inspector-v1" })) {
                if (-not $job.Ok) { Write-Host "[GGUF] skipping $($job.Out): adapter not promoted." -ForegroundColor DarkYellow; continue }
                Write-Host "[GGUF] Exporting $($job.Dir) -> $($job.Out) (Q4_K_M + Q8_0)..." -ForegroundColor Cyan
                & $TrainPy -c $ggufCode $job.Kind $job.Dir $job.Out
                if ($LASTEXITCODE -ne 0) { Write-Warning "GGUF export failed for $($job.Dir) ($LASTEXITCODE); adapter is intact." }
                Wait-GpuRelease
            }
        }
    }

    Write-Host "[Forge Mode] Re-indexing RAG 2..." -ForegroundColor Green
    & $PyExe tools/index_rag2_topology.py
    if ($LASTEXITCODE -ne 0) { throw "index_rag2_topology.py failed ($LASTEXITCODE)" }

}
finally {
    if ($RestartRag2) {
        Write-Host "[Forge Mode] Restarting RAG 2 server on 127.0.0.1:8768..." -ForegroundColor Green
        Start-Process -FilePath $PyExe -ArgumentList "bridge/rag2_server.py" -WorkingDirectory $RepoRoot -WindowStyle Hidden
    }
    Pop-Location
}
Write-Host "[Forge Mode] Sequential dual-model refinery cycle complete." -ForegroundColor Green
