<#
.SYNOPSIS
  Writes a one-file master checklist and copies it to the clipboard (read-only toward every repo; Windows PowerShell 5.1 safe).
.DESCRIPTION
  Collects the last 15 commits of bedrock-forge-2 and mule-protocol, the live RAG 2 /digest, and the "Open items" section of
  bedrock-forge-2\ROADMAP.md, then writes C:\Users\Nkara\.forge_logs\master_checklist.md (UTF-8, no BOM) and Set-Clipboard.
  Nothing in either repo is modified; a source that is unreachable becomes a one-line note instead of aborting the export.
#>
param(
    [string]$Forge2Root = "C:\Users\Nkara\bedrock-forge-2",
    [string]$MuleRoot = "C:\Users\Nkara\mule-protocol",
    [string]$DigestUrl = "http://127.0.0.1:8768/digest",
    [string]$OutFile = "C:\Users\Nkara\.forge_logs\master_checklist.md",
    [int]$Commits = 15,
    [switch]$NoClipboard
)
$ErrorActionPreference = "Stop"

function Get-RecentCommits([string]$Root, [int]$Count) {
    if (-not (Test-Path (Join-Path $Root ".git"))) { return @("(not a git repo: $Root)") }
    try {
        $out = & git -C $Root log "-$Count" "--date=short" "--format=%h %ad %s" 2>$null
        if ($LASTEXITCODE -ne 0) { return @("(git log failed in $Root)") }
        return @($out)
    } catch { return @("(git unavailable: $($_.Exception.Message))") }
}

function Get-DigestText([string]$Url) {
    try {
        $wc = New-Object System.Net.WebClient
        $wc.Encoding = [System.Text.Encoding]::UTF8
        return $wc.DownloadString($Url)
    } catch { return "(digest unreachable at $Url : $($_.Exception.Message))" }
}

function Get-OpenItems([string]$RoadmapPath) {
    if (-not (Test-Path $RoadmapPath)) { return @("(missing: $RoadmapPath)") }
    $lines = [System.IO.File]::ReadAllLines($RoadmapPath, [System.Text.Encoding]::UTF8)
    $start = -1
    for ($i = 0; $i -lt $lines.Length; $i++) { if ($lines[$i] -match '^##\s+Open items\s*$') { $start = $i; break } }
    if ($start -lt 0) { return @("(no '## Open items' section in $RoadmapPath)") }
    $body = @()
    for ($j = $start + 1; $j -lt $lines.Length; $j++) {
        if ($lines[$j] -match '^##\s') { break }
        $body += $lines[$j]
    }
    # keep the checklist scannable: drop trailing blank lines and the long "done" status paragraphs that follow the bullets
    $keep = @($body | Where-Object { $_ -match '^\s*-\s' -or $_ -match '^\s*\d+\.\s' })
    if ($keep.Count -eq 0) { $keep = @($body | Where-Object { $_.Trim() }) }
    return $keep
}

$stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm")
$sb = New-Object System.Text.StringBuilder
[void]$sb.AppendLine("# Master checklist ($stamp)")
[void]$sb.AppendLine("")
[void]$sb.AppendLine("## Open items (bedrock-forge-2 ROADMAP.md)")
foreach ($l in (Get-OpenItems (Join-Path $Forge2Root "ROADMAP.md"))) { [void]$sb.AppendLine(($l -replace '^\s*-\s', '- [ ] ')) }
[void]$sb.AppendLine("")
[void]$sb.AppendLine("## Last $Commits commits: bedrock-forge-2")
foreach ($c in (Get-RecentCommits $Forge2Root $Commits)) { [void]$sb.AppendLine("- $c") }
[void]$sb.AppendLine("")
[void]$sb.AppendLine("## Last $Commits commits: mule-protocol")
foreach ($c in (Get-RecentCommits $MuleRoot $Commits)) { [void]$sb.AppendLine("- $c") }
[void]$sb.AppendLine("")
[void]$sb.AppendLine("## Live RAG 2 digest ($DigestUrl)")
[void]$sb.AppendLine('```')
[void]$sb.AppendLine((Get-DigestText $DigestUrl).TrimEnd())
[void]$sb.AppendLine('```')

$text = $sb.ToString()
$dir = Split-Path -Parent $OutFile
if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force $dir | Out-Null }
[System.IO.File]::WriteAllText($OutFile, $text, (New-Object System.Text.UTF8Encoding($false)))
if (-not $NoClipboard) { Set-Clipboard -Value $text }
Write-Host ("[export_checklist] wrote {0} ({1} chars){2}" -f $OutFile, $text.Length, $(if ($NoClipboard) { "" } else { "; copied to clipboard" })) -ForegroundColor Green
