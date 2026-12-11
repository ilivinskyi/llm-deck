# Build release binary, run tests, and package dist\LLM-Deck-v0.2.0-win64.zip (+ Inno Setup exe if ISCC is installed).
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$version = '0.5.0'
$dist = Join-Path $repo 'dist'
$stage = Join-Path $dist "LLM-Deck-v$version-win64"

Push-Location $repo
try {
    '1. Running tests...'
    cargo test
    if ($LASTEXITCODE -ne 0) { throw 'cargo test failed' }

    '2. Building release binary...'
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw 'cargo build --release failed' }

    '2b. Building standalone single-file portable .exe...'
    cargo build --release --manifest-path "$repo\portable\Cargo.toml"
    if ($LASTEXITCODE -ne 0) { throw 'portable cargo build failed' }
    New-Item -ItemType Directory -Force $dist | Out-Null
    $portableExe = Join-Path $dist "LLM-Deck-v$version-portable.exe"
    Copy-Item "$repo\portable\target\release\llm-deck-portable.exe" $portableExe -Force
    "Portable: $portableExe ({0:N2} MB)" -f ((Get-Item $portableExe).Length / 1MB)

    '3. Staging release package...'
    Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $stage | Out-Null
    Copy-Item "$repo\target\release\llm-deck.exe" $stage
    Copy-Item "$repo\target\release\WebView2Loader.dll" $stage
    Copy-Item "$repo\assets\icon.ico" $stage
    Copy-Item "$repo\installer\install.ps1" $stage
    Copy-Item "$repo\installer\uninstall.ps1" $stage
    Copy-Item "$repo\README.md" $stage

    $zip = Join-Path $dist "LLM-Deck-v$version-win64.zip"
    Remove-Item -Force $zip -ErrorAction SilentlyContinue
    Compress-Archive -Path "$stage\*" -DestinationPath $zip
    Remove-Item -Recurse -Force $stage
    "Packaged: $zip ({0:N2} MB)" -f ((Get-Item $zip).Length / 1MB)

    $iscc = Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
    foreach ($candidate in @(
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
        'C:\Program Files\Inno Setup 6\ISCC.exe'
    )) {
        if (-not $iscc -and (Test-Path $candidate)) { $iscc = $candidate }
    }
    if ($iscc) {
        '4. Compiling Inno Setup installer...'
        & $iscc "$repo\installer\llm-deck.iss"
    } else {
        '4. Inno Setup (iscc) not found; skipped .exe setup compiler (use install.ps1 inside the zip).'
    }
} finally {
    Pop-Location
}
