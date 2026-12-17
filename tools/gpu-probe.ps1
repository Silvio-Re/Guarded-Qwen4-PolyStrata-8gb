# gpu-probe.ps1 - per-process GPU memory probe for Windows (WDDM).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File tools\gpu-probe.ps1
# or dot-source it and call gpu-probe2 repeatedly.
#
# Why this exists: on Windows, when a process's dedicated VRAM fills, the
# driver silently demotes allocations to shared (system RAM over PCIe).
# nvidia-smi cannot see this split; only the per-process GPU performance
# counters can. "the server launched" is NOT proof a config fits in VRAM.
#
# Reading the output:
#   - "shared" on the inference server = pinned host-memory tiering
#     (deliberate, expected on tiered engines) as long as it is stable
#     while "ded" swings; it is WDDM demotion if it tracks ded pressure.
#   - the SPILL flag fires when a process holds more dedicated memory
#     than the practical ceiling (total - desktop compositor).

function gpu-probe2 {
    $g = (nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader,nounits) -split ','
    $out = @()
    $out += ((Get-Date -Format HH:mm:ss) + " | VRAM " + $g[0].Trim() + "/" + $g[1].Trim() + " MiB | util " + $g[2].Trim() + "% | " + $g[3].Trim() + " W")
    $rows = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction SilentlyContinue)
    $map = @{}
    foreach ($r in $rows) {
        if ($r.Name -match 'pid_(\d+)_') {
            $procId = [int]$Matches[1]
            if (-not $map.ContainsKey($procId)) { $map[$procId] = [pscustomobject]@{ Ded = [double]0; Shr = [double]0 } }
            $map[$procId].Ded += [double]$r.DedicatedUsage
            $map[$procId].Shr += [double]$r.SharedUsage
        }
    }
    $totalMB = [double]$g[1].Trim()
    foreach ($procId in ($map.Keys | Sort-Object { -$map[$PSItem].Ded })) {
        $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
        $nm = if ($p) { $p.ProcessName } else { "exited" }
        $dedMB = [int][math]::Round($map[$procId].Ded / 1MB)
        $shrMB = [int][math]::Round($map[$procId].Shr / 1MB)
        $flag = if ($shrMB -gt 100 -and $dedMB -gt ($totalMB * 0.92)) { " <<< SPILL" } else { "" }
        $out += ("  " + $nm + " pid " + $procId + ": ded " + $dedMB + " MB, shared " + $shrMB + " MB" + $flag)
    }
    if ($map.Count -eq 0) { $out += "  no GPU process counters found" }
    $os = Get-CimInstance Win32_OperatingSystem
    $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -ErrorAction SilentlyContinue
    $freeGB = [math]::Round([double]$os.FreePhysicalMemory / 1MB, 1)
    $commitUsed = [math]::Round(([double]$os.TotalVirtualMemorySize - [double]$os.FreeVirtualMemory) / 1MB, 1)
    $commitTot = [math]::Round([double]$os.TotalVirtualMemorySize / 1MB, 1)
    $ramLine = "RAM free " + $freeGB + " GB, commit " + $commitUsed + "/" + $commitTot + " GB"
    if ($mem) { $ramLine += ", avail " + [math]::Round([double]$mem.AvailableMBytes / 1024, 1) + " GB" }
    $out += $ramLine
    $h = "DOWN"
    foreach ($u in @('http://127.0.0.1:1234/health','http://127.0.0.1:1234/v1/models')) {
        try { $r2 = Invoke-RestMethod $u -TimeoutSec 2; $h = if ($r2.status) { $r2.status } else { "UP" }; break } catch {}
    }
    $out += ("server 1234: " + $h)
    $out -join [Environment]::NewLine
}

gpu-probe2
