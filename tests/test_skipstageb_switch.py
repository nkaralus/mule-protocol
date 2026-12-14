"""The -SkipStageB switch guards in scripts/smelt.ps1."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_smelt_skipstageb_switch_is_declared_and_guards_stage_b() -> None:
    text = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")
    param = text[text.index("param("):text.index(")\n", text.index("param("))]
    assert "[switch]$SkipStageB" in param
    assert 'if ($SkipStageB) { Write-Host "[Stage B] skipped (-SkipStageB)."' in text       # Stage B training + eval skipped
    assert "(-not $SkipStageB) -and ($stageBApproved -or $ForceExportGguf)" in text         # EvalOnly: no Gemma GGUF export
    assert "-and -not $SkipStageB" in text                                                 # train path: no Gemma GGUF export
    assert 'if (-not $SkipStageB) { Save-PrevSnapshot "gemma_inspector"' in text            # promoted Gemma adapter left untouched
