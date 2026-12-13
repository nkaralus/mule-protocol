$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = "C:\Users\Nkara\AppData\Local\Programs\Python\Python312\pythonw.exe"
if (-not (Test-Path $Py)) { $Py = "pythonw" }

$p1 = Start-Process -FilePath $Py -ArgumentList (Join-Path $RepoRoot "bridge\rag_server.py") -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
$p2 = Start-Process -FilePath $Py -ArgumentList (Join-Path $RepoRoot "bridge\rag2_server.py") -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru

Start-Sleep -Seconds 1
Write-Host "RAG 1 (:8765) PID: $($p1.Id)"
Write-Host "RAG 2 (:8768) PID: $($p2.Id)"
