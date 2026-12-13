<#
.SYNOPSIS
  Two-Mode Foundry Orchestrator (Forge Mode <-> Smelt Mode) with 3-Phase Unsloth QLoRA Curriculum.
.DESCRIPTION
  1. Switches from Forge Mode to Smelt Mode (stops active RAG 2 / MCP / llama-server processes to free 16 GB System RAM).
  2. Runs `python -m mule_protocol.smelt --replay`.
  3. Runs `python -m mule_protocol.mutate_spatial --engine bedrock` and `python -m mule_protocol.export_bench`.
  4. Optionally (`-TrainQLoRA`) runs the 3-Phase Sequential Unsloth 4-bit QLoRA Curriculum
     (paged_adamw_8bit, r=16, lora_alpha=32, max_seq_length=2048, batch_size=1, grad_accum=8):
       - Phase 1: SFT warm-up (pure_steel_sft.jsonl, 1 epoch, lr=2e-4)
       - Phase 2: Layer 1 Syntax DPO (pure_steel_dpo_syntax.jsonl, beta=0.1, 1 epoch, lr=5e-5)
       - Phase 3: Layer 2 Spatial & Gate DPO (pure_steel_dpo_gates.jsonl, beta=0.2, 2 epochs, lr=3e-5)
     Followed by `python -m mule_protocol.eval_adapter` atomic promotion check.
  5. Re-indexes RAG 2 (`tools/index_rag2_topology.py`) and returns to Forge Mode.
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

    Write-Host "[Smelt Mode] Exporting SFT & Two-Tier DPO datasets via mule.prompt.build_messages..." -ForegroundColor Cyan
    $exportArgs = @("-m", "mule_protocol.export_bench")
    if ($IncludeThought) { $exportArgs += "--include-thought" }
    & $PyExe @exportArgs
    if ($LASTEXITCODE -ne 0) { throw "mule_protocol.export_bench failed ($LASTEXITCODE)" }

    Write-Host "[Smelt Mode] Running Bedrock Counterfactual Spatial Mutator..." -ForegroundColor Cyan
    & $PyExe -m mule_protocol.mutate_spatial --engine bedrock
    if ($LASTEXITCODE -ne 0) { throw "mule_protocol.mutate_spatial failed ($LASTEXITCODE)" }

    if ($TrainQLoRA) {
        Write-Host "[Smelt Mode] Launching 3-Phase Unsloth 4-bit QLoRA Curriculum for $Model on RTX 5070..." -ForegroundColor Yellow
        $modelId = if ($Model -eq "gemma4") { "unsloth/gemma-4-9b-it-bnb-4bit" } else { "unsloth/Qwen2.5-Coder-14B-Instruct-bnb-4bit" }
        $trainCode = @"
from unsloth import FastLanguageModel
from trl import DPOConfig, DPOTrainer, SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
from pathlib import Path

model, tokenizer = FastLanguageModel.from_pretrained(model_name='$modelId', max_seq_length=2048, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])

# Phase 1: SFT warm-up (1 epoch, lr=2e-4)
if Path('data/pure_steel_sft.jsonl').stat().st_size > 0:
    ds_sft = load_dataset('json', data_files='data/pure_steel_sft.jsonl', split='train')
    SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds_sft, args=TrainingArguments(
        per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
        num_train_epochs=1, learning_rate=2e-4, fp16=False, bf16=True, output_dir='data/qlora_phase1_sft')).train()

# Phase 2: Layer 1 Syntax DPO (beta=0.1, 1 epoch, lr=5e-5)
if Path('data/pure_steel_dpo_syntax.jsonl').stat().st_size > 0:
    ds_syn = load_dataset('json', data_files='data/pure_steel_dpo_syntax.jsonl', split='train')
    DPOTrainer(model=model, ref_model=None, tokenizer=tokenizer, train_dataset=ds_syn, args=DPOConfig(
        beta=0.1, per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
        num_train_epochs=1, learning_rate=5e-5, fp16=False, bf16=True, output_dir='data/qlora_phase2_dpo_syntax')).train()

# Phase 3: Layer 2 Spatial & Gate DPO (beta=0.2, 2 epochs, lr=3e-5)
if Path('data/pure_steel_dpo_gates.jsonl').stat().st_size > 0:
    ds_gate = load_dataset('json', data_files='data/pure_steel_dpo_gates.jsonl', split='train')
    DPOTrainer(model=model, ref_model=None, tokenizer=tokenizer, train_dataset=ds_gate, args=DPOConfig(
        beta=0.2, per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
        num_train_epochs=2, learning_rate=3e-5, fp16=False, bf16=True, output_dir='data/qlora_out')).train()
"@
        & $PyExe -c $trainCode
        if ($LASTEXITCODE -ne 0) { throw "3-Phase QLoRA training failed ($LASTEXITCODE)" }

        if ($EnableGrpo) {
            Write-Host "[Smelt Mode] Launching Phase 4 Unsloth GRPO (num_generations=4, verifiable MuleValidator+model_validate reward)..." -ForegroundColor Yellow
            $grpoCode = @"
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer
from datasets import load_dataset
from pathlib import Path
from difflib import SequenceMatcher
from mule.validator import MuleValidator

mv = MuleValidator()
def verifiable_reward(completions, **kwargs):
    rewards = []
    refs = kwargs.get('chosen', [])
    for idx, comp in enumerate(completions):
        ok, _, _ = mv.validate_raw(comp.strip())
        r = 1.0 if ok else -1.0
        if ok and idx < len(refs):
            sim = SequenceMatcher(None, comp.strip(), str(refs[idx])).ratio()
            if sim >= 0.7:
                r += 0.25
        rewards.append(r)
    return rewards

model, tokenizer = FastLanguageModel.from_pretrained(model_name='data/qlora_out', max_seq_length=2048, load_in_4bit=True)
ds_grpo = load_dataset('json', data_files='data/pure_steel_sft.jsonl', split='train')
GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=[verifiable_reward], train_dataset=ds_grpo, args=GRPOConfig(
    num_generations=4, max_completion_length=512, per_device_train_batch_size=1, gradient_accumulation_steps=8,
    optim='paged_adamw_8bit', num_train_epochs=1, learning_rate=1e-5, output_dir='data/qlora_out')).train()
"@
            & $PyExe -c $grpoCode
            if ($LASTEXITCODE -ne 0) { throw "Phase 4 GRPO failed ($LASTEXITCODE)" }
        }

        Write-Host "[Smelt Mode] Running Post-QLoRA Benchmark Gate (eval_adapter)..." -ForegroundColor Cyan
        & $PyExe -m mule_protocol.eval_adapter --prod current_prod_adapter --cand data/qlora_out
        if ($LASTEXITCODE -ne 0) { throw "Adapter promotion rejected by eval_adapter ($LASTEXITCODE)" }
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
Write-Host "[Forge Mode] Refinery cycle complete." -ForegroundColor Green
