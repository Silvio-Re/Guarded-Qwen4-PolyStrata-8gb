# install-guard.ps1 - install verbatim-guard into a PolyStrata root.
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-guard.ps1 -PolyStrataRoot "C:\path\to\PolyStrata"
#
# What it does:
#   1. copies guard.py, start-guard.bat and (if absent) config.json into
#      <PolyStrataRoot>\verbatim-guard\
#   2. creates a dedicated venv there (seeded from PolyStrata's own python)
#   3. pip-installs aiohttp + rapidfuzz into it
#   4. runs the guard selftest (25 cases) and fails if it does not pass
#
# Fail-closed: throws instead of guessing. Does not touch any PolyStrata file
# outside verbatim-guard\.

param(
    [Parameter(Mandatory = $true)]
    [string]$PolyStrataRoot
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$srcDir = Join-Path $repoRoot 'guard'
if (-not (Test-Path -LiteralPath (Join-Path $srcDir 'guard.py'))) { throw 'guard.py not found in the repo (expected .\guard\guard.py)' }
if (-not (Test-Path -LiteralPath (Join-Path $PolyStrataRoot 'terminal\strata.py'))) { throw ('not a PolyStrata root, terminal\strata.py not found under ' + $PolyStrataRoot) }

$guardDir = Join-Path $PolyStrataRoot 'verbatim-guard'
New-Item -ItemType Directory -Force -Path $guardDir | Out-Null
Copy-Item -LiteralPath (Join-Path $srcDir 'guard.py') -Destination $guardDir -Force
Copy-Item -LiteralPath (Join-Path $srcDir 'start-guard.bat') -Destination $guardDir -Force
if (-not (Test-Path -LiteralPath (Join-Path $guardDir 'config.json'))) {
    Copy-Item -LiteralPath (Join-Path $srcDir 'config.json') -Destination $guardDir -Force
    Write-Output ('config.json written to ' + (Join-Path $guardDir 'config.json') + ' - check listen/upstream ports')
} else {
    Write-Output 'config.json already present, kept as-is'
}

$seedPy = Join-Path $PolyStrataRoot 'terminal\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $seedPy)) { throw 'PolyStrata venv python not found at terminal\.venv\Scripts\python.exe (run the PolyStrata setup first)' }
$venvDir = Join-Path $guardDir '.venv'
$py = Join-Path $venvDir 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    & $seedPy -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw 'guard venv creation failed' }
}

& $py -m pip install --upgrade pip aiohttp rapidfuzz
if ($LASTEXITCODE -ne 0) { throw 'pip install failed (aiohttp, rapidfuzz)' }

& $py (Join-Path $guardDir 'guard.py') --selftest
if ($LASTEXITCODE -ne 0) { throw 'guard selftest FAILED - do not start the guard, inspect the output above' }

Write-Output ''
Write-Output ('guard installed at ' + $guardDir)
Write-Output 'start it with: verbatim-guard\start-guard.bat (keep the window open; it relaunches the guard if it dies)'
Write-Output 'then point your client at http://127.0.0.1:1235/v1'
