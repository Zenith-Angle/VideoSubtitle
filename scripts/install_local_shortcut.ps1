param(
    [string]$ReleaseDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'release'),
    [string]$ShortcutName = 'VideoSubtitle 本地版.lnk'
)
$ErrorActionPreference = 'Stop'

# Resolve against the user's real Desktop, including OneDrive redirection.
$releasePath = (Resolve-Path -LiteralPath $ReleaseDir).Path
$exePath = Join-Path $releasePath 'VideoSubtitle.exe'
$iconPath = Join-Path $releasePath 'VideoSubtitle.ico'
foreach ($required in @($exePath, $iconPath, (Join-Path $releasePath 'frontend/index.html'), (Join-Path $releasePath 'embedded-python/python.exe'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Missing local runtime artifact: $required" }
}
if ([IO.Path]::GetFileName($ShortcutName) -ne $ShortcutName -or -not $ShortcutName.EndsWith('.lnk', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'ShortcutName must be a .lnk filename without a directory.'
}
$desktopPath = [Environment]::GetFolderPath('Desktop')
$shortcutPath = Join-Path $desktopPath $ShortcutName
if (Test-Path -LiteralPath $shortcutPath) {
    $backupRoot = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'VideoSubtitle/shortcut-backups'
    New-Item -ItemType Directory -Path $backupRoot -Force | Out-Null
    $backupName = '{0}-{1}-{2}.lnk' -f [IO.Path]::GetFileNameWithoutExtension($ShortcutName), (Get-Date -Format 'yyyyMMdd-HHmmss'), [guid]::NewGuid().ToString('N').Substring(0, 6)
    Copy-Item -LiteralPath $shortcutPath -Destination (Join-Path $backupRoot $backupName)
}
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($shortcutPath)
$link.TargetPath = $exePath
$link.WorkingDirectory = $releasePath
$link.Arguments = ''
$link.IconLocation = "$iconPath,0"
$link.Description = 'VideoSubtitle 本地字幕工作室 - 单音轨识别、语境纠正与翻译'
$link.WindowStyle = 1
$link.Save()
$verified = $shell.CreateShortcut($shortcutPath)
if ($verified.TargetPath -ne $exePath -or $verified.WorkingDirectory -ne $releasePath -or $verified.IconLocation -ne "$iconPath,0") {
    throw 'Shortcut readback failed.'
}
if (-not ('VideoSubtitle.ShellRefresh' -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
namespace VideoSubtitle {
  public static class ShellRefresh {
    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    public static extern void SHChangeNotify(uint eventId, uint flags, string item1, IntPtr item2);
  }
}
"@
}
[VideoSubtitle.ShellRefresh]::SHChangeNotify(0x00002000, 0x0005, $shortcutPath, [IntPtr]::Zero)
Write-Output "Local shortcut ready: $shortcutPath"
Write-Output "Target: $exePath"
