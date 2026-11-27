<#
.SYNOPSIS
    Live dev runner for Chat Brain:
    - Runs as your live desktop wallpaper by default (`.\watch`).
    - Pass `window` to open a regular window instead (`.\watch window`).
    - Keeps the running wallpaper/window active while rebuilding .rs changes in the background.
    - Automatically restarts as soon as a rebuild succeeds.
    - Ignores shaders.wgsl because shaders hot-reload live inside the running GPU process.

.EXAMPLE
    .\watch
    .\watch window
    powershell -ExecutionPolicy Bypass -File .\watch.ps1
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

# Default to desktop wallpaper mode unless the user explicitly asks for `window`.
$launchArgs = @()
if (-not $AppArgs -or $AppArgs.Count -eq 0) {
    $launchArgs = @("wallpaper")
} elseif ($AppArgs[0] -ieq "window") {
    if ($AppArgs.Count -gt 1) {
        $launchArgs = $AppArgs[1..($AppArgs.Count - 1)]
    }
} else {
    $launchArgs = $AppArgs
}

# Keep "Continue" so cargo build progress on stderr never aborts the watcher in PowerShell 5.1.
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
$builtExe = Join-Path $root "target\debug\chat-brain.exe"
$liveDir  = Join-Path $root "target\debug"

$script:child = $null
$script:generation = 0

function Stop-StrayInstances {
    # Stop any leftover chat-brain.exe or chat-brain-live-*.exe in this repo so cargo never
    # hits "Access is denied (os error 5)" and no duplicate wallpaper holds Ctrl+Alt+B.
    $procs = Get-Process | Where-Object { $_.ProcessName -like "chat-brain*" }
    foreach ($p in $procs) {
        if ($script:child -and ($p.Id -eq $script:child.Id)) { continue }
        try {
            if ($p.Path -and $p.Path.StartsWith($liveDir, [System.StringComparison]::OrdinalIgnoreCase)) {
                Write-Host "[watch] stopping previous $($p.ProcessName) (PID $($p.Id))..." -ForegroundColor DarkYellow
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                $p.WaitForExit(2000) | Out-Null
            }
        } catch {}
    }
}

function Stop-LiveApp {
    if ($script:child -and -not $script:child.HasExited) {
        try {
            $script:child.Kill()
            $script:child.WaitForExit(2000) | Out-Null
        } catch {}
    }
    $script:child = $null
    # Clean up older stamped live executables that are no longer locked.
    Get-ChildItem -Path $liveDir -Filter "chat-brain-live-*.exe" -ErrorAction SilentlyContinue | ForEach-Object {
        Remove-Item $_.FullName -Force -ErrorAction SilentlyContinue
    }
}

function Copy-WithRetry($src, $dst) {
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        try {
            Copy-Item -Path $src -Destination $dst -Force -ErrorAction Stop
            return $true
        } catch {
            if ($attempt -eq 5) {
                Write-Host "[watch] failed to copy executable ($($_.Exception.Message))" -ForegroundColor Red
                return $false
            }
            Start-Sleep -Milliseconds 200
        }
    }
    return $false
}

function Build-And-Restart {
    Stop-StrayInstances
    Write-Host "`n[watch] building..." -ForegroundColor Cyan
    & cargo build
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[watch] build failed - keeping current session running." -ForegroundColor Yellow
        return
    }
    Stop-LiveApp
    $script:generation++
    $liveExe = Join-Path $liveDir ("chat-brain-live-{0}-{1}.exe" -f $PID, $script:generation)
    if (-not (Copy-WithRetry $builtExe $liveExe)) {
        return
    }
    $argDisplay = if ($launchArgs.Count -gt 0) { $launchArgs -join ' ' } else { "(window)" }
    Write-Host "[watch] launching chat-brain $argDisplay" -ForegroundColor Green
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $liveExe
    $psi.WorkingDirectory = $root
    $psi.UseShellExecute = $false
    if ($launchArgs.Count -gt 0) {
        $psi.Arguments = ($launchArgs | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join ' '
    }
    $script:child = [System.Diagnostics.Process]::Start($psi)
}

function Get-SourceSnapshot {
    $files = @(Get-ChildItem -Path (Join-Path $root "src") -Recurse -Filter "*.rs" -File)
    $cargo = Get-Item (Join-Path $root "Cargo.toml") -ErrorAction SilentlyContinue
    if ($cargo) { $files += $cargo }
    $map = @{}
    foreach ($f in $files) {
        $map[$f.FullName] = $f.LastWriteTimeUtc.Ticks
    }
    return $map
}

function Snapshots-Differ($a, $b) {
    if ($a.Count -ne $b.Count) { return $true }
    foreach ($k in $a.Keys) {
        if (-not $b.ContainsKey($k) -or $b[$k] -ne $a[$k]) { return $true }
    }
    return $false
}

Write-Host "[watch] shaders.wgsl hot-reloads live in-app; .rs edits auto-rebuild & restart. Ctrl+C to stop." -ForegroundColor DarkGray

try {
    $snapshot = Get-SourceSnapshot
    Build-And-Restart

    while ($true) {
        Start-Sleep -Milliseconds 300
        $next = Get-SourceSnapshot
        if (Snapshots-Differ $snapshot $next) {
            Start-Sleep -Milliseconds 250
            $snapshot = Get-SourceSnapshot
            Build-And-Restart
        }
    }
} finally {
    Stop-LiveApp
    Write-Host "`n[watch] stopped." -ForegroundColor DarkGray
}
