# make-launchers.ps1 - write the three stack launchers for a PolyStrata root.
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\make-launchers.ps1 -PolyStrataRoot "C:\path\to\PolyStrata"
#
# Creates:
#   1. <root>\start-all.bat                        idempotent full-stack launcher
#   2. <Desktop>\run-qwen4-gsq-iq3_xxs.bat         3-line forwarder to start-all.bat
#   3. <Startup>\polystrata-stack-launcher.cmd     same forwarder, runs at logon
#
# Rules encoded after a real failure (a generated forwarder whose long start
# line was split by a line break inside the path made cmd open Explorer
# instead of starting the stack):
#   - paths are built by concatenation, never embedded as long literals
#   - every file is written ASCII and verified by re-reading line by line
#   - existing files are backed up to <root>\update-work\ before overwriting

param(
    [Parameter(Mandatory = $true)]
    [string]$PolyStrataRoot,
    [string]$TerminalBatName = 'run-qwen4-gsq-iq3_xxs.bat'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

if (-not (Test-Path -LiteralPath (Join-Path $PolyStrataRoot 'terminal\strata.py'))) { throw ('not a PolyStrata root: ' + $PolyStrataRoot) }
$root = (Resolve-Path -LiteralPath $PolyStrataRoot).Path

$termBat = Join-Path $root ('terminal\' + $TerminalBatName)
$guardBat = Join-Path $root 'verbatim-guard\start-guard.bat'
if (-not (Test-Path -LiteralPath $termBat)) { throw ('terminal bat not found: ' + $termBat) }
if (-not (Test-Path -LiteralPath $guardBat)) { throw ('guard bat not found: ' + $guardBat + ' - install verbatim-guard first') }

$workDir = Join-Path $root 'update-work'
if (-not (Test-Path -LiteralPath $workDir)) { New-Item -ItemType Directory -Path $workDir | Out-Null }

function Write-VerifiedFile($path, $lines, $backupName) {
    if (Test-Path -LiteralPath $path) {
        Copy-Item -LiteralPath $path -Destination (Join-Path $workDir $backupName) -Force
        Write-Output ('BACKUP| ' + $backupName)
    }
    [System.IO.File]::WriteAllLines($path, $lines, [System.Text.Encoding]::ASCII)
    $check = [System.IO.File]::ReadAllLines($path)
    if ($check.Count -ne $lines.Count) { throw ('verification failed, line count: ' + $path) }
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($check[$i] -ne $lines[$i]) { throw ('verification failed, line ' + $i + ': ' + $path) }
    }
    Write-Output ('WROTE| ' + $path + ' (' + $lines.Count + ' lines, verified)')
}

# Health probe line shared by the launcher checks, built by concatenation so
# no source line carries a long literal.
$probeHead = 'powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -Uri '''
$probeTail = ''' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"'
$probe4 = $probeHead + 'http://127.0.0.1:1234/v1/models' + $probeTail
$probe5 = $probeHead + 'http://127.0.0.1:1235/v1/models' + $probeTail

$startAll = Join-Path $root 'start-all.bat'
$stackLines = @(
    '@echo off',
    'setlocal EnableDelayedExpansion',
    'title PolyStrata stack',
    'set "ROOT=%~dp0"',
    '',
    ($probe4 + ' && (echo PolyStrata already up on 1234) || (echo starting PolyStrata on 1234 & start "PolyStrata qwen4" "%ROOT%terminal\' + $TerminalBatName + '")'),
    '',
    ($probe5 + ' && (echo verbatim-guard already up on 1235) || (echo starting verbatim-guard on 1235 & start "" /min "%ROOT%verbatim-guard\start-guard.bat")'),
    '',
    'echo waiting for both ports ...',
    'set "N=0"',
    ':wait',
    'set "SRV=1"',
    'set "GRD=1"',
    ($probe4 + ' && set "SRV="'),
    ($probe5 + ' && set "GRD="'),
    'if not defined SRV if not defined GRD goto done',
    'set /a N+=1',
    'if %N% GEQ 100 goto timeout',
    'timeout /t 3 /nobreak >nul',
    'goto wait',
    ':done',
    'echo stack up: 1234 and 1235 answering',
    'goto end',
    ':timeout',
    'echo WARNING: ports did not both answer within 300 s',
    'pause',
    ':end'
)
Write-VerifiedFile $startAll $stackLines 'start-all.bat.pre-make.bak'

$forwardLine = 'start "" /min "' + $startAll + '"'
$forwardLines = @('@echo off', 'rem forwarder to start-all.bat, written by make-launchers.ps1', $forwardLine)

$desktopBat = Join-Path ([Environment]::GetFolderPath('Desktop')) $TerminalBatName
Write-VerifiedFile $desktopBat $forwardLines 'desktop-forwarder.pre-make.bak'

$startupCmd = Join-Path ([Environment]::GetFolderPath('Startup')) 'polystrata-stack-launcher.cmd'
Write-VerifiedFile $startupCmd $forwardLines 'stack-launcher.pre-make.bak'

Write-Output ''
Write-Output 'launchers written and verified:'
Write-Output ('  stack:   ' + $startAll)
Write-Output ('  desktop: ' + $desktopBat)
Write-Output ('  logon:   ' + $startupCmd)
Write-Output 'double-click the desktop bat, or run start-all.bat, to bring up 1234 + 1235'
