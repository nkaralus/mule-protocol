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
#>
param(
    [switch]$TrainQLoRA,
    [switch]$EnableGrpo,
    [ValidateSet("qwen2.5-coder", "gemma4")]
    [string]$Model = "qwen2.5-coder",
    [switch]$IncludeThought,
    [switch]$RestartRag2
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PyExe = "C:\Users\Nkara\bedrock-forge-2\.venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = "python"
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
        Write-Host "[Stage A] Launching Qwen 2.5 Coder 4-bit QLoRA (qwen-forge-v1)..." -ForegroundColor Yellow
        $stageACode = @"
import gc, torch
from unsloth import FastLanguageModel
from trl import DPOConfig, DPOTrainer, SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
from pathlib import Path

model, tokenizer = FastLanguageModel.from_pretrained(model_name='unsloth/Qwen2.5-Coder-14B-Instruct-bnb-4bit', max_seq_length=2048, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])

if Path('data/pure_steel_sft.jsonl').stat().st_size > 0:
    ds_sft = load_dataset('json', data_files='data/pure_steel_sft.jsonl', split='train')
    SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds_sft, args=TrainingArguments(
        per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
        num_train_epochs=1, learning_rate=2e-4, fp16=False, bf16=True, output_dir='data/qwen-forge-v1')).train()

if Path('data/pure_steel_dpo_syntax.jsonl').stat().st_size > 0:
    ds_syn = load_dataset('json', data_files='data/pure_steel_dpo_syntax.jsonl', split='train')
    DPOTrainer(model=model, ref_model=None, tokenizer=tokenizer, train_dataset=ds_syn, args=DPOConfig(
        beta=0.1, per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
        num_train_epochs=1, learning_rate=5e-5, fp16=False, bf16=True, output_dir='data/qwen-forge-v1')).train()

if Path('data/pure_steel_dpo_gates.jsonl').stat().st_size > 0:
    ds_gate = load_dataset('json', data_files='data/pure_steel_dpo_gates.jsonl', split='train')
    DPOTrainer(model=model, ref_model=None, tokenizer=tokenizer, train_dataset=ds_gate, args=DPOConfig(
        beta=0.2, per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
        num_train_epochs=2, learning_rate=3e-5, fp16=False, bf16=True, output_dir='data/qwen-forge-v1')).train()

model.save_pretrained('data/qwen-forge-v1')
del model, tokenizer
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"@
        & $PyExe -c $stageACode
        if ($LASTEXITCODE -ne 0) { throw "Stage A QLoRA failed ($LASTEXITCODE)" }

        if ($EnableGrpo) {
            Write-Host "[Stage A - Phase 4] Launching Unsloth GRPO (num_generations=4)..." -ForegroundColor Yellow
            $grpoCode = @"
import gc, torch
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer
from datasets import load_dataset
from difflib import SequenceMatcher
from mule.validator import MuleValidator

mv = MuleValidator()
def verifiable_reward(completions, **kwargs):
    rewards = []
    refs = kwargs.get('chosen', [])
    for idx, comp in enumerate(completions):
        ok, _, _ = mv.validate_raw(comp.strip())
        r = 1.0 if ok else -1.0
        if ok and idx < len(refs) and SequenceMatcher(None, comp.strip(), str(refs[idx])).ratio() >= 0.7:
            r += 0.25
        rewards.append(r)
    return rewards

model, tokenizer = FastLanguageModel.from_pretrained(model_name='data/qwen-forge-v1', max_seq_length=2048, load_in_4bit=True)
ds_grpo = load_dataset('json', data_files='data/pure_steel_sft.jsonl', split='train')
GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=[verifiable_reward], train_dataset=ds_grpo, args=GRPOConfig(
    num_generations=4, max_completion_length=512, per_device_train_batch_size=1, gradient_accumulation_steps=8,
    optim='paged_adamw_8bit', num_train_epochs=1, learning_rate=1e-5, output_dir='data/qwen-forge-v1')).train()
del model, tokenizer
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"@
            & $PyExe -c $grpoCode
            if ($LASTEXITCODE -ne 0) { throw "Phase 4 GRPO failed ($LASTEXITCODE)" }
        }

        Write-Host "[Stage A Eval] Running eval_adapter.py..." -ForegroundColor Cyan
        & $PyExe -m mule_protocol.eval_adapter --prod current_prod_adapter --cand data/qwen-forge-v1
        if ($LASTEXITCODE -ne 0) { throw "Stage A adapter rejected by eval_adapter ($LASTEXITCODE)" }

        Write-Host "[Stage B] Launching Gemma 4 E4B Vision Inspector QLoRA (gemma4-inspector-v1)..." -ForegroundColor Yellow
        $stageBCode = @"
import gc, torch
from unsloth import FastVisionModel
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
from pathlib import Path

if Path('data/pure_steel_vision_sft.jsonl').stat().st_size > 0:
    model, tokenizer = FastVisionModel.from_pretrained('unsloth/gemma-4-E4B-it-bnb-4bit', load_in_4bit=True)
    model = FastVisionModel.get_peft_model(model, r=16, lora_alpha=32)
    ds_vis = load_dataset('json', data_files='data/pure_steel_vision_sft.jsonl', split='train')
    SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds_vis, args=SFTConfig(
        per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
        num_train_epochs=2, learning_rate=1e-4, fp16=False, bf16=True, output_dir='data/gemma4-inspector-v1')).train()
    model.save_pretrained('data/gemma4-inspector-v1')
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"@
        & $PyExe -c $stageBCode
        if ($LASTEXITCODE -ne 0) { throw "Stage B Vision QLoRA failed ($LASTEXITCODE)" }

        Write-Host "[Stage B Eval] Running eval_adapter.py --mode vision..." -ForegroundColor Cyan
        & $PyExe -m mule_protocol.eval_adapter --mode vision --vision-path data/pure_steel_vision_sft.jsonl
        if ($LASTEXITCODE -ne 0) { throw "Stage B Vision eval failed ($LASTEXITCODE)" }
    }

    Write-Host "[Forge Mode] Re-indexing RAG 2..." -ForegroundColor Green
    & $PyExe tools/index_rag2_topology.py
    if ($LASTEXITCODE -ne 0) { throw "index_rag2_topology.py failed ($LASTEXITCODE)" }

    if ($RestartRag2) {
        Write-Host "[Forge Mode] Restarting RAG 2 server on 127.0.0.1:8768..." -ForegroundColor Green
        Start-Process -FilePath $PyExe -ArgumentList "bridge/rag2_server.py" -WorkingDirectory $RepoRoot -WindowStyle Hidden
    }
}
finally {
    Pop-Location
}
Write-Host "[Forge Mode] Sequential dual-model refinery cycle complete." -ForegroundColor Green
