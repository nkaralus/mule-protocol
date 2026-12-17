"""The -SkipPrep switch and the unpromoted-snapshot guard in scripts/smelt.ps1 (static checks; nothing is launched)."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEXT = (REPO / "scripts" / "smelt.ps1").read_text(encoding="utf-8")


def test_skipprep_declared_and_wraps_every_cpu_prep_step() -> None:
    param = TEXT[TEXT.index("param("):TEXT.index(")\n", TEXT.index("param("))]
    assert "[switch]$SkipPrep" in param
    start = TEXT.index("    if ($SkipPrep) {")
    els = TEXT.index("    } else {", start)
    end = TEXT.index("    if ($TrainQLoRA) {", els)
    inside = TEXT[els:end]
    for step in ("mule_protocol.smelt --replay", "mule_protocol.mutate_spatial", "mule_protocol.export_bench"):
        assert step in inside, step                      # all three run only in the else branch
        assert step not in TEXT[start:els]
    assert "required dataset missing" in TEXT[start:els]  # fails fast instead of training on nothing
    assert 'if ($SkipPrep -and $Round2) { throw' in TEXT


def test_prev_snapshot_not_overwritten_by_unpromoted_adapter() -> None:
    body = TEXT[TEXT.index("function Save-PrevSnapshot"):TEXT.index("Write-Host \"[Smelt Mode] Stopping active")]
    assert "LastWriteTime -gt $upd" in body and "keeping existing" in body
    assert body.index("keeping existing") < body.index("Remove-Item -Recurse -Force $dst")
