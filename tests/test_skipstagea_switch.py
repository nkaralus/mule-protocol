"""The -SkipStageA switch guards in scripts/smelt.ps1 (static checks; nothing is launched)."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEXT = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")


def test_skipstagea_declared_and_guards_every_stage_a_step() -> None:
    param = TEXT[TEXT.index("param("):TEXT.index(")\n", TEXT.index("param("))]
    assert "[switch]$SkipStageA" in param
    assert 'if (-not $SkipStageA) { Assert-FreeSpace "before Stage A"; Save-PrevSnapshot "qwen"' in TEXT   # no Qwen snapshot
    assert 'if ($SkipStageA) { Write-Host "[Stage A] skipped (-SkipStageA)' in TEXT                         # train + eval block bypassed
    assert TEXT.count("(-not $SkipStageA) -and ($stageAApproved -or $ForceExportGguf)") == 2               # no Qwen GGUF export (both paths)
    assert 'if ($SkipStageA) { Write-Host "[EvalOnly] Stage A skipped' in TEXT


def test_skipstagea_rejects_contradictory_flags() -> None:
    assert 'if ($SkipStageA -and $SkipStageB) { throw' in TEXT
    assert 'if ($SkipStageA -and $Round2) { throw' in TEXT


def test_stage_a_block_braces_balance() -> None:
    start = TEXT.index('if ($SkipStageA) { Write-Host "[Stage A] skipped')
    end = TEXT.index("# Hard reset between stages")
    # Single-quoted here-strings carry Python braces; strip them before counting PowerShell braces.
    import re
    body = re.sub(r"@'\n.*?\n'@", "", TEXT[start:end], flags=re.S)
    assert body.count("{") - body.count("}") == 0
