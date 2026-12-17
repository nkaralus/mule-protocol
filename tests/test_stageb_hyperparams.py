"""Stage B (Gemma vision inspector) defaults in scripts/smelt.ps1: R&D targets and the clean-start guarantee (static)."""
from __future__ import annotations

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEXT = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")


def _stage_b_python() -> str:
    start = TEXT.index("$stageBCode = @'")
    body = TEXT[start:TEXT.index("& $TrainPy -c $stageBCode", start)]
    parts = re.findall(r"@'\n(.*?)\n'@", body, flags=re.S)
    gpu_free = TEXT[TEXT.index("$gpuFree = @'"):]
    gpu_free = re.search(r"@'\n(.*?)\n'@", gpu_free, flags=re.S).group(1)
    return "\n".join([parts[0], gpu_free, parts[1]])


def test_stage_b_defaults_meet_rd_targets() -> None:
    param = TEXT[TEXT.index("param("):TEXT.index(")\n\n$ErrorActionPreference", TEXT.index("param("))]
    assert "[int]$StageBEpochs = 5" in param and "[double]$StageBLearningRate = 1.2e-4" in param and "[double]$StageBWarmupRatio = 0.1" in param
    code = _stage_b_python()
    ast.parse(code)  # the embedded trainer must stay valid Python
    assert "num_train_epochs=B_EPOCHS" in code and "learning_rate=B_LR" in code
    assert "lr_scheduler_type='cosine'" in code and "warmup_ratio=B_WARMUP" in code
    assert "r=16, lora_alpha=32" in code and "'MULE_B_EPOCHS', '5'" in code and '"' not in code  # PS 5.1 strips double quotes


def test_stage_b_always_starts_fresh_from_the_base_model() -> None:
    code = _stage_b_python()
    assert "FastVisionModel.from_pretrained(os.environ['MULE_VISION_MODEL']" in code   # base id, never OUT / -prev
    assert "get_peft_model(" in code                                                  # new LoRA weights every run
    assert "resume_from_checkpoint" not in code and "save_strategy='no'" in code       # Trainer cannot resume or checkpoint
    assert code.count("data/gemma4-inspector-v1") == 1                                # only the save target
    assert "$env:MULE_VISION_MODEL = $VisionModel" in TEXT
