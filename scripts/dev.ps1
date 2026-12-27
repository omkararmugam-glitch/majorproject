# The ONE way to run the app:  powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
#
# 1. stops whatever holds port 8501 (a stale Streamlit from an earlier run)
# 2. starts Streamlit once, on 8501 (the port comes from .streamlit/config.toml, never the command line)
# 3. prints the single address: http://localhost:8501
#
# If 8501 cannot be freed it names the process holding it and exits; it never moves to 8502.
param([string]$Python = "", [switch]$Check, [switch]$NoBrowser)
$ErrorActionPreference = "Stop"
$Port = 8501
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# Apply the same CPU limits after every restart, before importing numerical libraries.
foreach ($setting in @{ OMP_NUM_THREADS="2"; OPENBLAS_NUM_THREADS="1"; MKL_NUM_THREADS="2" }.GetEnumerator()) {
    if (-not [Environment]::GetEnvironmentVariable($setting.Key)) {
        [Environment]::SetEnvironmentVariable($setting.Key, $setting.Value, "Process")
    }
}
if (-not $Python) {
    if ($env:GRIDMIND_PYTHON) { $Python = $env:GRIDMIND_PYTHON }
    elseif (Test-Path -LiteralPath "$Root/.venv/Scripts/python.exe") { $Python = "$Root/.venv/Scripts/python.exe" }
    else { $Python = (Get-Command python -ErrorAction Stop).Source }
}
$probe = & $Python -c "import sys,inspect,streamlit,pandas,numpy,sklearn,pyarrow,pvlib,langgraph,httpx; assert 'on_change' in inspect.signature(streamlit.tabs).parameters, 'Streamlit must support lazy tabs'; print(sys.executable); print('Streamlit ' + streamlit.__version__)" 2>&1
if ($LASTEXITCODE -ne 0) { throw "GridMind environment check failed. Run with -Python pointing to the installed project environment. $probe" }
$probe | ForEach-Object { Write-Host $_ }
if ($Check) { Write-Host "Environment ready. No server or data was changed."; exit 0 }

$logRoot = Join-Path $Root "data/runtime"
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
# Ollama is optional for numerical pages, but start it when installed so a cold
# launch does not silently lose local explanations. Never download a model.
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
} catch {
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollama) {
        Start-Process -FilePath $ollama.Source -ArgumentList "serve" -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $logRoot "ollama.stdout.log") `
            -RedirectStandardError (Join-Path $logRoot "ollama.stderr.log") | Out-Null
    } else { Write-Host "Ollama is not installed. The Copilot will show its availability and reconnect control." }
}

function Get-PortHolder {
    Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique | Where-Object { $_ -gt 0 }
}

foreach ($procId in @(Get-PortHolder)) {
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    $name = if ($p) { $p.ProcessName } else { "unknown" }
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $procId" -ErrorAction Stop
    if ($owner.CommandLine -notmatch 'streamlit.*run.*app[/\\]main\.py') {
        throw "Port $Port is held by $name (PID $procId), not the GridMind entry point. It was left running."
    }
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
$server = Start-Process -FilePath $Python -ArgumentList "-m streamlit run app/main.py" `
    -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logRoot "streamlit.stdout.log") `
    -RedirectStandardError (Join-Path $logRoot "streamlit.stderr.log")
$ready = $false
for ($attempt = 0; $attempt -lt 25; $attempt++) {
    if ($server.HasExited) { throw "Streamlit exited. See data/runtime/streamlit.stderr.log" }
    try {
        $health = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/_stcore/health" -TimeoutSec 2
        if ($health.StatusCode -eq 200) { $ready = $true; break }
    } catch { Start-Sleep -Milliseconds 300 }
}
if (-not $ready) { throw "Streamlit did not become ready. See data/runtime/streamlit.stderr.log" }
Write-Host "GridMind ready; closing this launcher leaves the server running."
if (-not $NoBrowser) { Start-Process "http://localhost:$Port" }
