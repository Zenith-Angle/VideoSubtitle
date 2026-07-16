param(
    [string]$SourceDir = "release",
    [string]$OutputDir = "artifacts\VideoSubtitle-public",
    [string]$Python = "python",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $PSCommandPath
$projectRoot = (Resolve-Path (Join-Path $scriptDir "..")).Path
$sourcePath = (Resolve-Path (Join-Path $projectRoot $SourceDir)).Path
$artifactsRoot = [System.IO.Path]::GetFullPath((Join-Path $projectRoot "artifacts"))
$outputPath = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $OutputDir))
$artifactsPrefix = $artifactsRoot.TrimEnd('\') + '\'

if ($outputPath -notlike "$artifactsPrefix*") {
    throw "Public output must stay under $artifactsRoot"
}
if ($outputPath -eq $sourcePath -or $sourcePath.StartsWith($outputPath + '\')) {
    throw "Public output must not contain or replace the source release"
}
if (Test-Path -LiteralPath $outputPath) {
    if (-not $Force) {
        throw "Output exists: $outputPath. Use -Force to replace it."
    }
    Remove-Item -LiteralPath $outputPath -Recurse -Force
}
New-Item -ItemType Directory -Path $outputPath -Force | Out-Null

$allowList = @(
    "VideoSubtitle.exe",
    "frontend",
    "embedded-python",
    "MODELS.txt",
    "run-backend.ps1"
)
foreach ($name in $allowList) {
    $source = Join-Path $sourcePath $name
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination $outputPath -Recurse -Force
    }
}

& $Python (Join-Path $scriptDir "validate_public_artifact.py") $outputPath
if ($LASTEXITCODE -ne 0) {
    throw "Public artifact secret validation failed"
}
Write-Host "Public artifact prepared: $outputPath"
