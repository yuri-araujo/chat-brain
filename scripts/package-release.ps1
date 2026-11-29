<#
.SYNOPSIS
    Packages Chat Brain into an all-in-one portable Windows x86_64 release zip.
    Used both locally and by `.github/workflows/release.yml`.

.EXAMPLE
    .\scripts\package-release.ps1
    .\scripts\package-release.ps1 -Version 0.1.0 -SkipBuild
#>
param(
    [string]$Version = "",
    [string]$OutputDir = "dist",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot

if (-not $Version) {
    $cargoToml = Get-Content (Join-Path $repoRoot "Cargo.toml") -Raw
    if ($cargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        throw "Could not determine version from Cargo.toml"
    }
}
$Version = $Version.TrimStart("v")
$tag = "v$Version"

# 1. Ensure local ONNX embedding model & tokenizer exist (download if missing).
$modelDir = Join-Path $repoRoot "assets\models\multilingual-e5-small"
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null

$modelPath = Join-Path $modelDir "model.onnx"
$tokPath   = Join-Path $modelDir "tokenizer.json"

function Download-IfMissing([string]$Url, [string]$Dest) {
    if ((Test-Path $Dest) -and ((Get-Item $Dest).Length -gt 1024)) {
        Write-Host "[package] using existing $Dest"
        return
    }
    Write-Host "[package] downloading $Url -> $Dest"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $tmp = "$Dest.part"
    if (Test-Path $tmp) { Remove-Item $tmp -Force }
    Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing
    Move-Item -Force $tmp $Dest
}

Download-IfMissing `
    "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx" `
    $modelPath
Download-IfMissing `
    "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json" `
    $tokPath

# 2. Build release binary unless -SkipBuild was passed.
if (-not $SkipBuild) {
    Write-Host "[package] building cargo release binary..."
    cargo build --release --locked
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release failed with exit code $LASTEXITCODE"
    }
}

$exePath = Join-Path $repoRoot "target\release\chat-brain.exe"
if (-not (Test-Path $exePath)) {
    throw "Missing release binary: $exePath"
}

# 3. Assemble clean portable staging folder.
$outRoot    = if ([System.IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $repoRoot $OutputDir }
$bundleName = "chat-brain-$tag-windows-x86_64"
$stageRoot  = Join-Path $outRoot $bundleName
$stageApp   = Join-Path $stageRoot "chat-brain"

if (Test-Path $stageRoot) { Remove-Item $stageRoot -Recurse -Force }
New-Item -ItemType Directory -Force -Path $stageApp | Out-Null

# Core executable + any sibling runtime DLLs (e.g. DirectML.dll / onnxruntime.dll).
Copy-Item $exePath -Destination $stageApp
Get-ChildItem (Join-Path $repoRoot "target\release") -Filter "*.dll" -File | ForEach-Object {
    Copy-Item $_.FullName -Destination $stageApp
}

# Convenience launcher for direct desktop wallpaper mode.
$wallpaperCmd = "@echo off`r`nstart `"`" `"%~dp0chat-brain.exe`" wallpaper`r`n"
[System.IO.File]::WriteAllText((Join-Path $stageApp "Start Wallpaper.cmd"), $wallpaperCmd, [System.Text.Encoding]::ASCII)

# Sample dataset & documentation.
Copy-Item (Join-Path $repoRoot "conversations.json") -Destination $stageApp
if (Test-Path (Join-Path $repoRoot "README.md")) {
    Copy-Item (Join-Path $repoRoot "README.md") -Destination $stageApp
}
if (Test-Path (Join-Path $repoRoot "LICENSE")) {
    Copy-Item (Join-Path $repoRoot "LICENSE") -Destination $stageApp
}

# Assets: icon, bundled fonts, and local ONNX embedding model.
$stageAssets = Join-Path $stageApp "assets"
New-Item -ItemType Directory -Force -Path (Join-Path $stageAssets "fonts") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $stageAssets "models\multilingual-e5-small") | Out-Null

if (Test-Path (Join-Path $repoRoot "assets\chat-brain.ico")) {
    Copy-Item (Join-Path $repoRoot "assets\chat-brain.ico") -Destination $stageAssets
}
Copy-Item (Join-Path $repoRoot "assets\fonts\*") -Destination (Join-Path $stageAssets "fonts") -Recurse
Copy-Item $modelPath -Destination (Join-Path $stageAssets "models\multilingual-e5-small\model.onnx")
Copy-Item $tokPath   -Destination (Join-Path $stageAssets "models\multilingual-e5-small\tokenizer.json")

# Companion browser extension (Firefox Nightly & Brave/Chromium).
Copy-Item (Join-Path $repoRoot "extension") -Destination (Join-Path $stageApp "extension") -Recurse

# 4. Compress into portable .zip and write SHA256SUMS.txt.
New-Item -ItemType Directory -Force -Path $outRoot | Out-Null
$zipPath = Join-Path $outRoot "$bundleName.zip"
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }

Write-Host "[package] creating $zipPath..."
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $stageRoot,
    $zipPath,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $false
)

$hash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$sumPath = Join-Path $outRoot "SHA256SUMS.txt"
[System.IO.File]::WriteAllText($sumPath, "$hash  $bundleName.zip`n", [System.Text.Encoding]::ASCII)

# Clean up staging directory after zipping.
Remove-Item $stageRoot -Recurse -Force

$sizeMb = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
Write-Host "[package] done: $zipPath ($sizeMb MB)"
Write-Host "[package] sha256: $hash"
