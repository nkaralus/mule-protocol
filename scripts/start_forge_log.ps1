<#
.SYNOPSIS
  Tee a PowerShell session (e.g. the localhost:7681 terminal) into C:\Users\Nkara\.forge_logs so RAG 2 /digest can tail it.
.EXAMPLE
  . C:\Users\Nkara\mule-protocol\scripts\start_forge_log.ps1    # defines Start-ForgeLog and starts logging as "session"
  Start-ForgeLog -Name build                                    # or name the log: build_<timestamp>.log
#>
param([string]$Name = 'session')

function Start-ForgeLog {
    [CmdletBinding()]
    param(
        [string]$Name = 'session',
        [string]$LogDir = (Join-Path $env:USERPROFILE '.forge_logs'),
        [int]$KeepDays = 3
    )
    if (-not (Test-Path -LiteralPath $LogDir)) { New-Item -ItemType Directory -Force -Path $LogDir | Out-Null }
    $safe = ($Name -replace '[^A-Za-z0-9_.-]', '_')
    $path = Join-Path $LogDir ('{0}_{1}.log' -f $safe, (Get-Date -Format 'yyyyMMdd_HHmmss'))
    # prune only this folder's own *.log files older than KeepDays
    Get-ChildItem -LiteralPath $LogDir -Filter '*.log' -File -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-$KeepDays) } |
        Remove-Item -Force -ErrorAction SilentlyContinue
    try { Stop-Transcript -ErrorAction Stop | Out-Null } catch { }   # one transcript per session
    Start-Transcript -Path $path -Append | Out-Null
    Write-Host "Forge log: $path"
    return $path
}

# Run directly (`.\start_forge_log.ps1 [-Name x]`) or dot-source (`. .\start_forge_log.ps1 [-Name x]`): both start logging.
$null = Start-ForgeLog -Name $Name
