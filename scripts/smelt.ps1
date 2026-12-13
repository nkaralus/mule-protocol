<#
.SYNOPSIS
  Two-Mode Foundry Orchestrator (Forge Mode <-> Smelt Mode) for the 3-Stage Forge Refinery.
.DESCRIPTION
  1. Switches from Forge Mode to Smelt Mode (stops active RAG 2 / watcher processes to free System RAM).
  2. Runs `python -m mule_protocol.smelt --replay` (Scrapyard -> Slag Cleaner -> Bloom Steel Replay Crucible).
  3. Runs `python -m mule_protocol.export_bench` (SFT + Layer 1 Syntax DPO + Layer 2 Gate DPO).
  4. Optionally launches Unsloth 4-bit QLoRA (`paged_adamw_8bit`, `batch_size=1`) for Qwen 2.5 Coder 9B/14B or Gemma 4 E4B/9B on RTX 5070.
  5. Re-indexes RAG 2 (`tools/index_rag2_topology.py`) and returns to Forge Mode.
#>
param(
    [switch]$TrainQLoRA,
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

Write-Host "[Smelt Mode] Stopping active RAG 2 / watcher processes to free System RAM..." -ForegroundColor Cyan
Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='llama-server.exe'" | Where-Object {
    $_.CommandLine -match "rag2_server\.py|rag_server\.py|llama-server"
} | ForEach-Object {
    Write-Host "  Stopping PID $($_.ProcessId): $($_.Name)"
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

Push-Location $RepoRoot
try {
    Write-Host "[Smelt Mode] Running Tier 2 Smelter + Offline Replay Crucible..." -ForegroundColor Cyan
    & $PyExe -m mule_protocol.smelt --replay
    if ($LASTEXITCODE -ne 0) { throw "mule_protocol.smelt failed ($LASTEXITCODE)" }

    Write-Host "[Smelt Mode] Exporting SFT & Two-Layer DPO datasets via mule.prompt.build_messages..." -ForegroundColor Cyan
    $exportArgs = @("-m", "mule_protocol.export_bench")
    if ($IncludeThought) { $exportArgs += "--include-thought" }
    & $PyExe @exportArgs
    if ($LASTEXITCODE -ne 0) { throw "mule_protocol.export_bench failed ($LASTEXITCODE)" }

    if ($TrainQLoRA) {
        Write-Host "[Smelt Mode] Launching Unsloth 4-bit QLoRA (paged_adamw_8bit, batch_size=1) for $Model on RTX 5070..." -ForegroundColor Yellow
        $modelId = if ($Model -eq "gemma4") { "unsloth/gemma-4-9b-it-bnb-4bit" } else { "unsloth/Qwen2.5-Coder-14B-Instruct-bnb-4bit" }
        $trainCode = @"
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
model, tokenizer = FastLanguageModel.from_pretrained(model_name='$modelId', max_seq_length=2048, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, target_modules=['q_proj','k_proj','v_proj','o_proj'])
ds = load_dataset('json', data_files='data/pure_steel_sft.jsonl', split='train')
trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=TrainingArguments(
    per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
    max_steps=60, fp16=False, bf16=True, output_dir='data/qlora_out'))
trainer.train()
"@
        & $PyExe -c $trainCode
        if ($LASTEXITCODE -ne 0) { throw "QLoRA training failed ($LASTEXITCODE)" }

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
