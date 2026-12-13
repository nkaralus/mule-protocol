param(
    [Parameter(Mandatory=$true)]
    [string]$ExtensionId
)

$Repo = "C:\Users\Nkara\mule-protocol"
$ManifestPath = "$Repo\bridge\com.nkaralus.mule_bridge.json"

$ManifestObj = @{
    name = "com.nkaralus.mule_bridge"
    description = "Mule Sovereign Bridge Native Host"
    path = "$Repo\bridge\chrome_host.bat"
    type = "stdio"
    allowed_origins = @("chrome-extension://$ExtensionId/")
}

$ManifestObj | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $ManifestPath

$RegPath = "HKCU:\Software\Google\Chrome\NativeMessagingHosts\com.nkaralus.mule_bridge"
New-Item -Path $RegPath -Force | Out-Null
Set-ItemProperty -Path $RegPath -Name "(Default)" -Value $ManifestPath

Write-Host "Registered Native Messaging host for chrome-extension://$ExtensionId/" -ForegroundColor Green
