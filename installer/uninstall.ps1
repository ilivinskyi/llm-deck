# Per-user uninstaller for LLM Deck.
#   powershell -ExecutionPolicy Bypass -File uninstall.ps1 [-Purge]
param(
    [string] $InstallDir = "$env:LOCALAPPDATA\LLM Deck",
    # Also remove saved preferences in %APPDATA%\LLMDeck
    [switch] $Purge
)
$ErrorActionPreference = 'SilentlyContinue'

Get-Process llm-deck | Stop-Process -Force
Start-Sleep -Milliseconds 500

Remove-Item (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\LLM Deck.lnk') -Force
Remove-Item (Join-Path ([Environment]::GetFolderPath('Desktop')) 'LLM Deck.lnk') -Force
Remove-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' -Name 'LLMDeck' -Force
Remove-Item -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\LLMDeck' -Recurse -Force

if ($Purge) {
    Remove-Item (Join-Path $env:APPDATA 'LLMDeck') -Recurse -Force
}

if (Test-Path $InstallDir) {
    # Schedule removal after this script exits if running from inside InstallDir
    Start-Process cmd.exe -WindowStyle Hidden -ArgumentList "/c timeout /t 2 /nobreak >nul & rmdir /s /q `"$InstallDir`""
}

'LLM Deck uninstalled.'
