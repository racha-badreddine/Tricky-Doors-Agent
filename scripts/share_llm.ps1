# Share this laptop's Ollama with a teammate through a Cloudflare quick tunnel (docs/remote-llm.md).
#   .\scripts\share_llm.ps1                  # uses qwen2.5:7b-instruct
#   .\scripts\share_llm.ps1 -Model qwen2.5:3b
# Prints the line the teammate pastes into PowerShell:  $env:TD_LLM_URL = "https://....trycloudflare.com/v1"
# Keep this window open while they run; Ctrl+C closes the tunnel. The URL has no password: share it only
# with the team and close the tunnel when the tests are done.
param([string]$Model = "qwen2.5:7b-instruct")
$ErrorActionPreference = "Stop"

$tools = Join-Path (Split-Path $PSScriptRoot -Parent) ".tools"
$bin = Join-Path $tools "cloudflared.exe"
if (-not (Test-Path $bin)) {
    New-Item -ItemType Directory -Force $tools | Out-Null
    Write-Host "Downloading cloudflared (once)..."
    Invoke-WebRequest -UseBasicParsing -OutFile $bin `
        -Uri "https://github.com/cloudflare/cloudflared/releases/download/2025.2.1/cloudflared-windows-amd64.exe"
}

try {
    $models = Invoke-RestMethod -Uri "http://localhost:11434/v1/models" -TimeoutSec 5
} catch {
    Write-Host "Ollama is not running on this laptop. Start it (Start menu -> Ollama, or 'ollama serve') and run this again." -ForegroundColor Red
    exit 1
}
if (-not ($models.data | Where-Object { $_.id -eq $Model })) {
    Write-Host "Model $Model is not installed. Run: ollama pull $Model" -ForegroundColor Red
    exit 1
}

$log = Join-Path $env:TEMP "td-llm-tunnel.log"
Remove-Item $log -ErrorAction SilentlyContinue
# Ollama only answers requests addressed to localhost, so the tunnel rewrites the Host header.
$tunnel = Start-Process -FilePath $bin -PassThru -NoNewWindow -RedirectStandardError $log -ArgumentList @(
    "tunnel", "--no-autoupdate", "--url", "http://localhost:11434", "--http-host-header", "localhost:11434")

$url = $null
for ($i = 0; $i -lt 90 -and -not $url; $i++) {
    Start-Sleep -Seconds 1
    if ($tunnel.HasExited) { break }
    $hit = Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($hit) { $url = $hit.Matches[0].Value }
}
if (-not $url) {
    Write-Host "The tunnel did not start; see $log" -ForegroundColor Red
    if (-not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id }
    exit 1
}

# The public name can take a few seconds to resolve: check it from here before handing it out.
$ok = $false
for ($i = 0; $i -lt 30 -and -not $ok; $i++) {
    try { Invoke-RestMethod -Uri "$url/v1/models" -TimeoutSec 10 | Out-Null; $ok = $true } catch { Start-Sleep -Seconds 3 }
}
if (-not $ok) { Write-Host "Tunnel is up but $url does not answer yet; try the line below in a minute." -ForegroundColor Yellow }

Write-Host ""
Write-Host "Send this line to your teammate (model on this laptop: $Model):" -ForegroundColor Green
Write-Host "`$env:TD_LLM_URL = `"$url/v1`""
Write-Host ""
Write-Host "Keep this window open while they run. Ctrl+C closes the tunnel."
try { Wait-Process -Id $tunnel.Id } finally { if (-not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id } }
