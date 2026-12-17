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
.PARAMETER VisionModel
  Stage B base model (default Gemma 4 E2B 4-bit: fits 12 GB VRAM / 16 GB RAM; E4B needs ~12 GB free host RAM to offload).
.PARAMETER SkipStageA
  Skip Stage A (Qwen): no snapshot, SFT/DPO/GRPO training, eval or GGUF export for qwen-forge-v1, so `-TrainQLoRA -SkipStageA -ForceStageB` runs only Stage B (Gemma vision inspector). Also honoured by -EvalOnly. Cannot be combined with -SkipStageB or -Round2.
.PARAMETER SkipPrep
  Skip every CPU prep step before training (Tier 2 Smelter + Offline Replay Crucible, mutate_spatial, export_bench) so the datasets already on disk (e.g. the class-balanced 140-row data/pure_steel_vision_sft.jsonl) are trained on exactly as they are. Fails fast if a needed dataset is missing. Cannot be combined with -Round2 (its curriculum is built in those steps).
.PARAMETER StageBEpochs
  Stage B (Gemma vision inspector) training epochs (default 5). -MaxSteps > 0 still caps total steps.
.PARAMETER StageBLearningRate
  Stage B peak learning rate (default 1.2e-4), cosine decay.
.PARAMETER StageBWarmupRatio
  Stage B warmup as a fraction of total optimizer steps (default 0.1).
.PARAMETER SkipStageB
  Train / eval / export only Stage A (Qwen). Implied automatically while data/active_models.json has gemma_inspector.promoted = true (see -ForceStageB).
.PARAMETER ForceStageB
  Run Stage B (gemma4-inspector-v1 train / eval / -prev snapshot / GGUF export) even though the promoted Gemma inspector would otherwise be protected. -SkipStageB still wins.
.PARAMETER Round2
  Round 2 curriculum (implies -TrainQLoRA; mutually exclusive with -EvalOnly): export_bench (counterfactuals preserved) -> mutate_spatial --engine bedrock --render-som --crop-to-locus -> export_bench --round2-mix, then Stage A's DPO phases train on data/pure_steel_round2_mix.jsonl (L1_SYNTAX rows at beta 0.1, the rest at beta 0.2). max_grad_norm = 0.5 in every trainer.
.PARAMETER EvalOnly
  No training. Stops RAG 2 / llama-server to free host RAM, runs eval_adapter.py on the ALREADY-SAVED adapters (Stage A data/qwen-forge-v1 holdout+canary, Stage B data/gemma4-inspector-v1 blind 2x2 SoM vision), exports GGUFs (add -ForceExportGguf to export even when an eval did not promote), updates data/active_models.json and restarts RAG 2. Run it from a standalone terminal, not a background shell.
.PARAMETER ForceExportGguf
  Export GGUF for adapters even when eval_adapter did not promote them or MaxSteps > 0 (smoke checks only).
.PARAMETER LockWaitMinutes
  Max minutes to wait for harvest_addon.py / shop_floor.py to stop writing the RAG 2 SQLite DB before failing cleanly.
.PARAMETER ExportGguf
  After eval_adapter promotes an adapter, export it to GGUF (Q4_K_M for qwen, Q8_0 for gemma; pre-built llama-quantize.exe, no CMake) under models\gguf\ (default true; skipped when MaxSteps > 0).
#>
param(
    [switch]$TrainQLoRA,
    [switch]$EnableGrpo,
    [ValidateSet("qwen2.5-coder", "gemma4")]
    [string]$Model = "qwen2.5-coder",
    [switch]$IncludeThought,
    [bool]$RestartRag2 = $true,
    [int]$MaxSteps = 0,
    [bool]$ExportGguf = $true,
    [string]$VisionModel = "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit",
    [switch]$SkipStageA,
    [switch]$SkipPrep,
    [ValidateRange(1, 20)][int]$StageBEpochs = 5,
    [ValidateRange(1e-6, 1e-3)][double]$StageBLearningRate = 1.2e-4,
    [ValidateRange(0.0, 0.5)][double]$StageBWarmupRatio = 0.1,
    [switch]$SkipStageB,
    [switch]$ForceStageB,
    [switch]$ForceExportGguf,
    [switch]$EvalOnly,
    [switch]$Round2,
    [int]$LockWaitMinutes = 15
)

$ErrorActionPreference = "Stop"
if ($SkipStageA -and $SkipStageB) { throw "-SkipStageA and -SkipStageB together would skip every stage." }
if ($SkipStageA -and $Round2) { throw "-SkipStageA and -Round2 are mutually exclusive (Round 2 only reshapes Stage A DPO data)." }
if ($SkipPrep -and $Round2) { throw "-SkipPrep and -Round2 are mutually exclusive (Round 2 builds its curriculum in the prep steps)." }
$stageAApproved = $false; $stageBApproved = $false
if ($Round2 -and $EvalOnly) { throw "-Round2 and -EvalOnly are mutually exclusive (Round2 trains, EvalOnly never does)." }
if ($Round2) { $TrainQLoRA = $true }  # Round 2 is a training run
# Protect a promoted Stage B: skip its train / eval / -prev snapshot / GGUF export unless -ForceStageB.
$StageBPromoted = $false
$ActiveRegistry = Join-Path (Split-Path -Parent $PSScriptRoot) "data\active_models.json"
if (Test-Path $ActiveRegistry) { try { $StageBPromoted = [bool]((Get-Content $ActiveRegistry -Raw | ConvertFrom-Json -ErrorAction Stop).gemma_inspector.promoted) } catch { $StageBPromoted = $false } }
if ($StageBPromoted -and -not $ForceStageB -and -not $SkipStageB) {
    $SkipStageB = $true
    Write-Host "[Stage B] gemma4-inspector-v1 is promoted in active_models.json: skipping Stage B (pass -ForceStageB to rerun it)." -ForegroundColor DarkYellow
}
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PyExe = "C:\Users\Nkara\bedrock-forge-2\.venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = "python"
}
# Training / eval interpreter: dedicated CUDA + Unsloth venv (torch cu128, unsloth, trl, datasets, peft, bitsandbytes).
$TrainPy = Join-Path $RepoRoot ".venv-train\Scripts\python.exe"
if (($TrainQLoRA -or $EvalOnly) -and -not (Test-Path $TrainPy)) {
    throw "Training venv missing: $TrainPy (create it with CUDA torch + unsloth + trl + datasets)"
}

# SQLite lock guard: never start while a harvest / shop-floor writer owns the RAG 2 database.
function Get-DbWriters {
    Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" | Where-Object {
        $_.CommandLine -match "harvest_addon\.py|shop_floor\.py" -and $_.ProcessId -ne $PID
    }
}
$lockDeadline = (Get-Date).AddMinutes($LockWaitMinutes)
while ($true) {
    $writers = @(Get-DbWriters)
    if ($writers.Count -eq 0) { break }
    if ((Get-Date) -gt $lockDeadline) {
        throw "RAG 2 DB writers still running after $LockWaitMinutes min (PIDs: $(($writers | ForEach-Object ProcessId) -join ', ')); refusing to smelt over them."
    }
    Write-Host "[Smelt Mode] Waiting for DB writers to finish (PIDs: $(($writers | ForEach-Object ProcessId) -join ', '))..." -ForegroundColor DarkYellow
    Start-Sleep -Seconds 15
}

# Disk guard: abort rather than fill C: (model merges / GGUF intermediates are tens of GB).
$MinFreeGB = 45
function Assert-FreeSpace([string]$Where) {
    $free = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
    if ($free -lt $MinFreeGB) { throw "DISK GUARD ($Where): only $free GB free on C:, need >= $MinFreeGB GB. Aborting before any training/export." }
    Write-Host "[Disk] $Where : $free GB free on C: (min $MinFreeGB)" -ForegroundColor DarkGray
}

function Set-ActiveModel([string]$Key, [string]$Adapter, [string]$GgufDir, [bool]$Promoted) {
    $path = Join-Path $RepoRoot "data\active_models.json"
    $doc = @{}
    if (Test-Path $path) { try { $doc = Get-Content $path -Raw | ConvertFrom-Json -ErrorAction Stop | ForEach-Object { $h = @{}; $_.PSObject.Properties | ForEach-Object { $h[$_.Name] = $_.Value }; $h } } catch { $doc = @{} } }
    $gguf = @(Get-ChildItem (Join-Path $RepoRoot $GgufDir) -Filter *.gguf -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    $doc[$Key] = [ordered]@{ adapter = (Join-Path $RepoRoot $Adapter); gguf = $gguf; promoted = $Promoted; updated = (Get-Date).ToString("o") }
    $doc | ConvertTo-Json -Depth 6 | Set-Content -Path $path -Encoding utf8
    Write-Host "[Active] $Key -> $($gguf -join ', ') (promoted=$Promoted)" -ForegroundColor Cyan
}

function Save-PrevSnapshot([string]$Key, [string]$Adapter) {
    # Before QLoRA overwrites $Adapter, keep the currently PROMOTED copy at <adapter>-prev so eval_adapter compares the new
    # candidate against it instead of against itself. Unpromoted / absent adapter: no snapshot (eval falls back to base_model).
    $reg = Join-Path $RepoRoot "data\active_models.json"
    $src = Join-Path $RepoRoot $Adapter
    $dst = "$src-prev"
    if (-not (Test-Path $reg)) { Write-Host "[Snapshot] $Key : no active_models.json; eval will compare against base_model." -ForegroundColor DarkYellow; return }
    $promoted = $false
    try { $doc = Get-Content $reg -Raw | ConvertFrom-Json -ErrorAction Stop; $promoted = [bool]($doc.$Key.promoted) } catch { $promoted = $false }
    if (-not ($promoted -and (Test-Path (Join-Path $src "adapter_model.safetensors")))) {
        Write-Host "[Snapshot] $Key : no promoted adapter on disk; eval will compare against base_model." -ForegroundColor DarkYellow
        return
    }
    # An adapter written AFTER the registry's `updated` stamp is an unpromoted run (e.g. a -MaxSteps smoke test): copying it
    # would destroy the good -prev copy, so keep the existing snapshot instead.
    try {
        $upd = [datetime]$doc.$Key.updated
        if ((Get-Item (Join-Path $src "adapter_model.safetensors")).LastWriteTime -gt $upd -and (Test-Path $dst)) {
            Write-Warning "[Snapshot] $Key : $Adapter is newer than its promotion stamp (unpromoted run); keeping existing $Adapter-prev."
            return
        }
    } catch { }
    if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }  # only our own previous snapshot
    Copy-Item -Recurse -Force $src $dst
    if (Test-Path (Join-Path $dst "_runs")) { Remove-Item -Recurse -Force (Join-Path $dst "_runs") }
    Write-Host "[Snapshot] $Key : $Adapter -> $Adapter-prev (previous promoted adapter)." -ForegroundColor Cyan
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
    if ($EvalOnly) {
        # Zero-retrain recovery: evaluate + export adapters that are already on disk. RAG 2 / llama-server were stopped above.
        Assert-FreeSpace "EvalOnly start"
        $qwenAdapter = "data/qwen-forge-v1"; $gemmaAdapter = "data/gemma4-inspector-v1"
        foreach ($a in @($(if (-not $SkipStageA) { $qwenAdapter }), $(if (-not $SkipStageB) { $gemmaAdapter }))) {
            if ($a -and -not (Test-Path (Join-Path $RepoRoot "$a\adapter_model.safetensors"))) { throw "EvalOnly: saved adapter missing: $a\adapter_model.safetensors (train first)" }
        }
        $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"; $env:TOKENIZERS_PARALLELISM = "false"; $env:PYTHONUNBUFFERED = "1"
        function Wait-GpuIdle([int]$BelowMiB = 1500) {
            for ($i = 0; $i -lt 30; $i++) {
                $used = [int](& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
                if ($used -lt $BelowMiB) { return }
                Start-Sleep -Seconds 2
            }
        }
        Wait-GpuIdle
        if ($SkipStageA) { Write-Host "[EvalOnly] Stage A skipped (-SkipStageA)." -ForegroundColor DarkYellow } else {
        Write-Host "[EvalOnly] Stage A eval on $qwenAdapter (holdout + canary)..." -ForegroundColor Cyan
        & $TrainPy -m mule_protocol.eval_adapter --prod current_prod_adapter --cand $qwenAdapter
        $evalA = $LASTEXITCODE
        if ($evalA -notin 0, 2) { throw "eval_adapter crashed for Stage A ($evalA)" }
        $stageAApproved = ($evalA -eq 0)
        Wait-GpuIdle
        }
        $stageBApproved = $false
        if (-not $SkipStageB) {
            Write-Host "[EvalOnly] Stage B blind 2x2 SoM vision eval on $gemmaAdapter..." -ForegroundColor Cyan
            & $TrainPy -m mule_protocol.eval_adapter --mode vision --vision-path data/pure_steel_vision_sft.jsonl --adapter $gemmaAdapter
            $evalB = $LASTEXITCODE
            if ($evalB -notin 0, 2) { throw "Stage B Vision eval failed ($evalB)" }
            $stageBApproved = ($evalB -eq 0)
            Wait-GpuIdle
        }
        if ($ExportGguf) {
            New-Item -ItemType Directory -Force (Join-Path $RepoRoot "models\gguf") | Out-Null
            foreach ($job in @(
                @{ Ok = ((-not $SkipStageA) -and ($stageAApproved -or $ForceExportGguf)); Key = "qwen"; Kind = "text"; Dir = $qwenAdapter; Out = "models/gguf/qwen-forge-v1"; Quant = "Q4_K_M"; Promoted = $stageAApproved },
                @{ Ok = ((-not $SkipStageB) -and ($stageBApproved -or $ForceExportGguf)); Key = "gemma_inspector"; Kind = "vision"; Dir = $gemmaAdapter; Out = "models/gguf/gemma4-inspector-v1"; Quant = "Q8_0"; Promoted = $stageBApproved })) {
                if (-not $job.Ok) { Write-Host "[GGUF] skipping $($job.Out): adapter not promoted (use -ForceExportGguf)." -ForegroundColor DarkYellow; continue }
                Assert-FreeSpace "before GGUF export $($job.Out)"
                Write-Host "[GGUF] $($job.Dir) -> $($job.Out) ($($job.Quant), pre-built llama-quantize.exe, no CMake)..." -ForegroundColor Cyan
                & $TrainPy scripts/export_gguf.py $job.Kind $job.Dir $job.Out $job.Quant
                if ($LASTEXITCODE -ne 0) { Write-Warning "GGUF export failed for $($job.Dir) ($LASTEXITCODE); adapter is intact."; continue }
                if ($job.Kind -eq "vision" -and -not (Get-ChildItem (Join-Path $RepoRoot $job.Out) -Filter "mmproj-*.gguf" -ErrorAction SilentlyContinue)) { Write-Warning "vision GGUF $($job.Out) has no mmproj-*.gguf projector; llama.cpp cannot take images with it."; continue }
                Set-ActiveModel $job.Key $job.Dir $job.Out ([bool]$job.Promoted)
                Wait-GpuIdle
            }
        }
        Write-Host "[Forge Mode] Re-indexing RAG 2..." -ForegroundColor Green
        & $PyExe tools/index_rag2_topology.py
        Write-Host "[EvalOnly] done. Stage A promoted=$stageAApproved, Stage B promoted=$stageBApproved. Scorecard: adapter_eval_telemetry in data/system_topology_rag.sqlite." -ForegroundColor Green
        return  # the finally block below restarts RAG 2 and prints free disk
    }

    if ($SkipPrep) {
        Write-Host "[Smelt Mode] -SkipPrep: Tier 2 Smelter, mutate_spatial and export_bench skipped; training on the datasets already on disk." -ForegroundColor DarkYellow
        $need = @()
        if (-not $SkipStageB) { $need += "data\pure_steel_vision_sft.jsonl" }
        if (-not $SkipStageA) { $need += "data\pure_steel_sft.jsonl", "data\pure_steel_dpo_syntax.jsonl", "data\pure_steel_dpo_gates.jsonl" }
        foreach ($f in $need) { if (-not (Test-Path (Join-Path $RepoRoot $f))) { throw "-SkipPrep: required dataset missing: $f (run once without -SkipPrep)." } }
    } else {
        Write-Host "[Smelt Mode] Running Tier 2 Smelter + Offline Replay Crucible..." -ForegroundColor Cyan
        & $PyExe -m mule_protocol.smelt --replay
        if ($LASTEXITCODE -ne 0) { throw "mule_protocol.smelt failed ($LASTEXITCODE)" }

        if ($Round2) {
            # Canonical Round 2 curriculum: export (counterfactual pool preserved) -> mutate -> export with the 60/40 mix.
            Write-Host "[Round 2] 1/3 export_bench (preserving counterfactuals)..." -ForegroundColor Cyan
            & $PyExe -m mule_protocol.export_bench
            if ($LASTEXITCODE -ne 0) { throw "export_bench (round 2, step 1) failed ($LASTEXITCODE)" }
            Write-Host "[Round 2] 2/3 mutate_spatial --engine bedrock --render-som --crop-to-locus..." -ForegroundColor Cyan
            & $PyExe -m mule_protocol.mutate_spatial --engine bedrock --render-som --crop-to-locus
            if ($LASTEXITCODE -ne 0) { throw "mutate_spatial (round 2, step 2) failed ($LASTEXITCODE)" }
            Write-Host "[Round 2] 3/3 export_bench --round2-mix (60% real / 40% counterfactual, mean-1.0 weights)..." -ForegroundColor Cyan
            & $PyExe -m mule_protocol.export_bench --round2-mix
            if ($LASTEXITCODE -ne 0) { throw "export_bench --round2-mix failed ($LASTEXITCODE)" }
            if (-not (Test-Path (Join-Path $RepoRoot "data\pure_steel_round2_mix.jsonl"))) { throw "pure_steel_round2_mix.jsonl was not written" }
            $env:MULE_ROUND2 = "1"
        } else {
        Write-Host "[Smelt Mode] Running Bedrock Counterfactual Spatial Mutator (--render-som)..." -ForegroundColor Cyan
        & $PyExe -m mule_protocol.mutate_spatial --engine bedrock --render-som
        if ($LASTEXITCODE -ne 0) { throw "mule_protocol.mutate_spatial failed ($LASTEXITCODE)" }

        Write-Host "[Smelt Mode] Exporting SFT, Two-Tier DPO, & 2x2 SoM Vision datasets..." -ForegroundColor Cyan
        $exportArgs = @("-m", "mule_protocol.export_bench")
        if ($IncludeThought) { $exportArgs += "--include-thought" }
        & $PyExe @exportArgs
        if ($LASTEXITCODE -ne 0) { throw "mule_protocol.export_bench failed ($LASTEXITCODE)" }
        }

    }

    if ($TrainQLoRA) {
        if (-not $SkipStageA) { Assert-FreeSpace "before Stage A"; Save-PrevSnapshot "qwen" "data/qwen-forge-v1" }
        if (-not $SkipStageB) { Save-PrevSnapshot "gemma_inspector" "data/gemma4-inspector-v1" }
        # Python training code lives in single-quoted here-strings: no PowerShell interpolation, and NO double
        # quotes inside (PS 5.1 strips them when passing -c). Parameters travel through environment variables.
        $env:MULE_MAX_STEPS = "$MaxSteps"
        $env:MULE_VISION_MODEL = $VisionModel
        $env:MULE_B_EPOCHS = "$StageBEpochs"
        $env:MULE_B_LR = $StageBLearningRate.ToString('R', [cultureinfo]::InvariantCulture)
        $env:MULE_B_WARMUP = $StageBWarmupRatio.ToString('R', [cultureinfo]::InvariantCulture)
        $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
        $env:TOKENIZERS_PARALLELISM = "false"
        $env:PYTHONUNBUFFERED = "1"
        if ($MaxSteps -gt 0) {
            Write-Host "[Smelt Mode] PRE-FLIGHT: every trainer capped at max_steps=$MaxSteps." -ForegroundColor Magenta
            if (-not $ForceExportGguf) { Write-Host "  GGUF export skipped (pass -ForceExportGguf to test it)." -ForegroundColor Magenta; $ExportGguf = $false }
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

        if ($SkipStageA) { Write-Host "[Stage A] skipped (-SkipStageA): Qwen snapshot, training, eval and GGUF export are all bypassed." -ForegroundColor DarkYellow } else {
        Show-GpuMemory "before Stage A"
        Write-Host "[Stage A] Launching Qwen 2.5 Coder 4-bit QLoRA (qwen-forge-v1)..." -ForegroundColor Yellow
        $stageACode = @'
import gc, json, os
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
ROUND2 = os.environ.get('MULE_ROUND2') == '1'
MIX = 'data/pure_steel_round2_mix.jsonl'  # Round 2: 60% real / 40% counterfactual, repeats carry priority, weight mean 1.0

def drop_ref(m):
    # trl adds a 'ref' LoRA adapter per DPOTrainer when ref_model=None; remove it so the next phase can add its own.
    try:
        if 'ref' in getattr(m, 'peft_config', {}):
            m.set_adapter('default')
            m.delete_adapter('ref')
    except Exception as e:
        print('drop_ref warning:', e)

def holdout_ids():
    p = Path('data/eval_holdout.jsonl')
    if not p.is_file():
        return set()
    return {json.loads(l).get('id') for l in p.read_text(encoding='utf-8').splitlines() if l.strip()}

HELD = holdout_ids()
print('STAGE_A_HOLDOUT_EXCLUDED', len(HELD))

def load_train(path, cols, syntax=None):
    ds = load_dataset('json', data_files=path, split='train')
    if HELD:
        ds = ds.filter(lambda r: r['id'] not in HELD)
    if syntax is not None:  # Round 2 mix: L1_SYNTAX rows feed the beta 0.1 phase, everything else the beta 0.2 phase
        ds = ds.filter(lambda r: (r['layer'] == 'L1_SYNTAX') == syntax)
    return ds.select_columns(cols)

def has_rows(p):
    return Path(p).is_file() and Path(p).stat().st_size > 0

def common(**kw):
    base = dict(per_device_train_batch_size=1, gradient_accumulation_steps=8, optim='paged_adamw_8bit',
                max_steps=MS, bf16=True, fp16=False, logging_steps=1, save_strategy='no', report_to='none',
                max_length=SEQ, seed=3407, max_grad_norm=0.5)  # 0.5: big multi-bone geo diffs must not spike LoRA grads
    base.update(kw)
    return base

model, tokenizer = FastLanguageModel.from_pretrained(model_name='unsloth/Qwen2.5-Coder-14B-Instruct-bnb-4bit', max_seq_length=SEQ, load_in_4bit=True, dtype=None)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0, bias='none',
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    use_gradient_checkpointing='unsloth', random_state=3407)

if has_rows('data/pure_steel_sft.jsonl'):
    ds = load_train('data/pure_steel_sft.jsonl', ['qwen_chatml'])
    SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=SFTConfig(
        output_dir=OUT + '/_runs/sft', dataset_text_field='qwen_chatml', num_train_epochs=1, learning_rate=2e-4, **common())).train()
    free_gpu()

if has_rows(MIX if ROUND2 else 'data/pure_steel_dpo_syntax.jsonl'):
    ds = load_train(MIX if ROUND2 else 'data/pure_steel_dpo_syntax.jsonl', ['prompt', 'chosen', 'rejected'], True if ROUND2 else None)
    tr = DPOTrainer(model=model, ref_model=None, processing_class=tokenizer, train_dataset=ds, args=DPOConfig(
        output_dir=OUT + '/_runs/dpo_syntax', beta=0.1, num_train_epochs=1, learning_rate=5e-5, **common()))
    tr.train()
    del tr
    drop_ref(model)
    free_gpu()

if has_rows(MIX if ROUND2 else 'data/pure_steel_dpo_gates.jsonl'):
    ds = load_train(MIX if ROUND2 else 'data/pure_steel_dpo_gates.jsonl', ['prompt', 'chosen', 'rejected'], False if ROUND2 else None)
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
        }

        # Hard reset between stages: Stage B starts in a fresh interpreter with an empty GPU.
        [System.GC]::Collect()
        Wait-GpuRelease
        Show-GpuMemory "between stages"

        if ($SkipStageB) { Write-Host "[Stage B] skipped (-SkipStageB)." -ForegroundColor DarkYellow } else {
        if (-not $SkipStageB) { Assert-FreeSpace "before Stage B" }
        Write-Host "[Stage B] Launching Gemma 4 Vision Inspector QLoRA on $VisionModel (gemma4-inspector-v1)..." -ForegroundColor Yellow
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
B_EPOCHS = int(os.environ.get('MULE_B_EPOCHS', '5'))
B_LR = float(os.environ.get('MULE_B_LR', '1.2e-4'))
B_WARMUP = float(os.environ.get('MULE_B_WARMUP', '0.1'))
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
    model, tokenizer = FastVisionModel.from_pretrained(os.environ['MULE_VISION_MODEL'], load_in_4bit=True, use_gradient_checkpointing='unsloth')
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers=True, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True, r=16, lora_alpha=32, lora_dropout=0, bias='none',
        random_state=3407, use_gradient_checkpointing='unsloth')
    FastVisionModel.for_training(model)
    print('STAGE_B_CONFIG base=' + os.environ['MULE_VISION_MODEL'] + ' fresh_lora=True resume=False epochs=%d lr=%g sched=cosine warmup=%g r=16 alpha=32' % (B_EPOCHS, B_LR, B_WARMUP))
    SFTTrainer(model=model, processing_class=tokenizer, data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=convs, args=SFTConfig(
            output_dir=OUT + '/_runs/vision', per_device_train_batch_size=1, gradient_accumulation_steps=8,
            optim='paged_adamw_8bit', num_train_epochs=B_EPOCHS, max_steps=(MAX_STEPS if MAX_STEPS > 0 else -1),
            learning_rate=B_LR, lr_scheduler_type='cosine', warmup_ratio=B_WARMUP, bf16=True, fp16=False, logging_steps=1, save_strategy='no', report_to='none',
            remove_unused_columns=False, dataset_text_field='', dataset_kwargs={'skip_prepare_dataset': True},
            max_length=2048, seed=3407, max_grad_norm=0.5)).train()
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
        & $TrainPy -m mule_protocol.eval_adapter --mode vision --vision-path data/pure_steel_vision_sft.jsonl --adapter data/gemma4-inspector-v1
        $evalB = $LASTEXITCODE
        if ($evalB -eq 0) { $stageBApproved = $true }
        elseif ($evalB -eq 2) { Write-Warning "Stage B adapter NOT promoted by eval_adapter (needs +0.05 over base, >= 0.50 accuracy and >= 15 holdout rows); skipping its GGUF export." }
        else { throw "Stage B Vision eval failed ($evalB)" }
        }

        if ($ExportGguf) {
            $ggufRoot = Join-Path $RepoRoot "models\gguf"
            New-Item -ItemType Directory -Force $ggufRoot | Out-Null
            foreach ($job in @(
                @{ Ok = ((-not $SkipStageA) -and ($stageAApproved -or $ForceExportGguf)); Kind = "text";   Dir = "data/qwen-forge-v1";       Out = "models/gguf/qwen-forge-v1"; Quant = "Q4_K_M" },
                @{ Ok = (($stageBApproved -or $ForceExportGguf) -and -not $SkipStageB); Kind = "vision"; Dir = "data/gemma4-inspector-v1"; Out = "models/gguf/gemma4-inspector-v1"; Quant = "Q8_0" })) {
                if (-not $job.Ok) { Write-Host "[GGUF] skipping $($job.Out): adapter not promoted." -ForegroundColor DarkYellow; continue }
                Assert-FreeSpace "before GGUF export $($job.Out)"
                Write-Host "[GGUF] Exporting $($job.Dir) -> $($job.Out) (f16 -> $($job.Quant) via pre-built llama-quantize.exe, no CMake)..." -ForegroundColor Cyan
                & $TrainPy scripts/export_gguf.py $job.Kind $job.Dir $job.Out $job.Quant
                if ($LASTEXITCODE -ne 0) { Write-Warning "GGUF export failed for $($job.Dir) ($LASTEXITCODE); adapter is intact." }
                else { Set-ActiveModel $(if ($job.Kind -eq "text") { "qwen" } else { "gemma_inspector" }) $job.Dir $job.Out ([bool]$job.Ok) }
                Wait-GpuRelease
            }
        }
    }

    Write-Host "[Forge Mode] Re-indexing RAG 2..." -ForegroundColor Green
    & $PyExe tools/index_rag2_topology.py
    if ($LASTEXITCODE -ne 0) { throw "index_rag2_topology.py failed ($LASTEXITCODE)" }

}
finally {
    Write-Host ("[Disk] End of smelt: {0} GB free on C:" -f [math]::Round((Get-PSDrive C).Free / 1GB, 1)) -ForegroundColor Cyan
    if ($RestartRag2) {
        Write-Host "[Forge Mode] Restarting RAG 2 server on 127.0.0.1:8768..." -ForegroundColor Green
        Start-Process -FilePath $PyExe -ArgumentList "bridge/rag2_server.py" -WorkingDirectory $RepoRoot -WindowStyle Hidden
    }
    Pop-Location
}
Write-Host "[Forge Mode] Sequential dual-model refinery cycle complete." -ForegroundColor Green
