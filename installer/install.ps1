# Per-user installer for LLM Deck (no administrator rights required).
# Works both from a release bundle (next to llm-deck.exe) and from the repo root (uses target\release).
#   powershell -ExecutionPolicy Bypass -File .\installer\install.ps1 [-Desktop] [-AutoStart] [-Launch]
param(
    [string] $InstallDir = "$env:LOCALAPPDATA\LLM Deck",
    [switch] $NoDesktop,
    [switch] $AutoStart,
    [switch] $Launch
)
$ErrorActionPreference = 'Stop'
$version = '0.4.0'

# Locate source binaries (either beside this script in a release zip, or in repo target\release)
$candidates = @(
    $PSScriptRoot,
    (Join-Path (Split-Path $PSScriptRoot -Parent) 'target\release')
)
$srcDir = $candidates | Where-Object { Test-Path (Join-Path $_ 'llm-deck.exe') } | Select-Object -First 1
if (-not $srcDir) {
    throw 'llm-deck.exe not found. Run "cargo build --release" first, or run install.ps1 from a release package.'
}
$dllPath = Join-Path $srcDir 'WebView2Loader.dll'
if (-not (Test-Path $dllPath)) {
    throw "WebView2Loader.dll not found next to llm-deck.exe in $srcDir"
}

# Stop existing instance before copying files
$running = Get-Process llm-deck -ErrorAction SilentlyContinue
if ($running) {
    'Stopping running LLM Deck...'
    $running | Stop-Process -Force
    Start-Sleep -Milliseconds 600
}

New-Item -ItemType Directory -Force $InstallDir | Out-Null
Copy-Item (Join-Path $srcDir 'llm-deck.exe') $InstallDir -Force
Copy-Item $dllPath $InstallDir -Force

$iconCandidates = @(
    (Join-Path $PSScriptRoot 'icon.ico'),
    (Join-Path (Split-Path $PSScriptRoot -Parent) 'assets\icon.ico')
)
$iconSrc = $iconCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($iconSrc) { Copy-Item $iconSrc (Join-Path $InstallDir 'icon.ico') -Force }

$uninstallSrc = Join-Path $PSScriptRoot 'uninstall.ps1'
if (Test-Path $uninstallSrc) { Copy-Item $uninstallSrc (Join-Path $InstallDir 'uninstall.ps1') -Force }

$exeDest = Join-Path $InstallDir 'llm-deck.exe'
$iconDest = if (Test-Path (Join-Path $InstallDir 'icon.ico')) { Join-Path $InstallDir 'icon.ico' } else { "$exeDest,0" }

function New-Shortcut([string] $LinkPath, [string] $TargetPath, [string] $IconLocation, [string] $Description) {
    $shell = New-Object -ComObject WScript.Shell
    $sc = $shell.CreateShortcut($LinkPath)
    $sc.TargetPath = $TargetPath
    $sc.WorkingDirectory = Split-Path $TargetPath -Parent
    $sc.IconLocation = $IconLocation
    $sc.Description = $Description
    $sc.Save()
}

$startMenu = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\LLM Deck.lnk'
New-Shortcut $startMenu $exeDest $iconDest 'Local LLM Server Control Panel (Basalt + llama.cpp)'

if (-not $NoDesktop) {
    $desktop = Join-Path ([Environment]::GetFolderPath('Desktop')) 'LLM Deck.lnk'
    New-Shortcut $desktop $exeDest $iconDest 'Local LLM Server Control Panel (Basalt + llama.cpp)'
}

# Register in Windows Settings -> Apps -> Installed Apps (per-user, no admin needed)
$uninstKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\LLMDeck'
New-Item -Path $uninstKey -Force | Out-Null
$uninstCmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$InstallDir\uninstall.ps1`""
$props = @{
    DisplayName     = 'LLM Deck'
    DisplayVersion  = $version
    Publisher       = 'ilivinskyi'
    InstallLocation = $InstallDir
    DisplayIcon     = $iconDest
    UninstallString = $uninstCmd
    NoModify        = 1
    NoRepair        = 1
}
foreach ($k in $props.Keys) {
    New-ItemProperty -Path $uninstKey -Name $k -Value $props[$k] -Force | Out-Null
}

if ($AutoStart) {
    New-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' `
        -Name 'LLMDeck' -Value "`"$exeDest`"" -Force | Out-Null
}

"Installed LLM Deck v$version to $InstallDir"
"Start Menu shortcut: $startMenu"
if (-not $NoDesktop) { 'Desktop shortcut:    created' }
if ($Launch) { Start-Process $exeDest }
