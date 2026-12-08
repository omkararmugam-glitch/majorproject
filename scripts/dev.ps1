# The ONE way to run the app:  powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
#
# 1. stops whatever holds port 8501 (a stale Streamlit from an earlier run)
# 2. starts Streamlit once, on 8501 (the port comes from .streamlit/config.toml, never the command line)
# 3. prints the single address: http://localhost:8501
#
# If 8501 cannot be freed it names the process holding it and exits; it never moves to 8502.
$ErrorActionPreference = "Stop"
$Port = 8501
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Get-PortHolder {
    Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique | Where-Object { $_ -gt 0 }
}

foreach ($procId in @(Get-PortHolder)) {
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    $name = if ($p) { $p.ProcessName } else { "unknown" }
    Write-Host "Stopping $name (PID $procId) holding port $Port"
    try { Stop-Process -Id $procId -Force -ErrorAction Stop } catch {
        Write-Host "Could not stop PID ${procId}: $($_.Exception.Message)"
    }
}

# wait up to 10 s for the port to be released
$deadline = (Get-Date).AddSeconds(10)
while ((Get-PortHolder) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 250 }

$still = @(Get-PortHolder)
if ($still.Count -gt 0) {
    foreach ($procId in $still) {
        $p = Get-CimInstance Win32_Process -Filter "ProcessId = $procId" -ErrorAction SilentlyContinue
        $what = if ($p) { "$($p.Name) (PID $procId): $($p.CommandLine)" } else { "PID $procId" }
        Write-Host "Port $Port is still held by $what"
    }
    Write-Host "Not starting: the app runs on $Port only. Stop that process (or run this from an elevated shell) and try again."
    exit 1
}

# src/ edits reload too: Streamlit watches files under PYTHONPATH as well as app/
$env:PYTHONPATH = $Root
Write-Host "http://localhost:$Port"
python -m streamlit run app/main.py
