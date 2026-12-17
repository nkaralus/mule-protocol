"""scripts/export_checklist.ps1 stays read-only toward the repos and PS 5.1 safe (static checks; the script is not run)."""
from __future__ import annotations

import re
from pathlib import Path

TEXT = (Path(__file__).resolve().parent.parent / "scripts" / "export_checklist.ps1").read_text(encoding="utf-8")


def test_export_checklist_sources_and_outputs() -> None:
    assert "http://127.0.0.1:8768/digest" in TEXT and "ROADMAP.md" in TEXT and "Open items" in TEXT
    assert r"C:\Users\Nkara\.forge_logs\master_checklist.md" in TEXT and "Set-Clipboard" in TEXT
    assert "[int]$Commits = 15" in TEXT and "UTF8Encoding($false)" in TEXT  # no BOM


def test_export_checklist_is_read_only_and_ps51_safe() -> None:
    code = re.sub(r"<#.*?#>", "", TEXT, flags=re.S)
    assert not re.search(r"git\b[^\n]*\b(add|commit|push|checkout|reset|clean|stash)\b", code)
    assert "&&" not in code and "||" not in code and "?." not in code and "??" not in code  # not available in PS 5.1
    assert "ConvertFrom-Json -AsHashtable" not in code
