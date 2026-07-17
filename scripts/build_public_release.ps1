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

# A reused embedded runtime can contain state from older releases. Remove only
# the known generated paths inside the already-contained public output.
$runtimeStatePaths = @(
    "embedded-python\backend\config.json",
    "embedded-python\backend\cache",
    "embedded-python\backend\logs",
    "embedded-python\logs"
)
$outputPrefix = $outputPath.TrimEnd('\') + '\'
foreach ($relativePath in $runtimeStatePaths) {
    $candidate = [System.IO.Path]::GetFullPath((Join-Path $outputPath $relativePath))
    if ($candidate -notlike "$outputPrefix*") {
        throw "Refusing to remove runtime state outside public output: $candidate"
    }
    if (Test-Path -LiteralPath $candidate) {
        Remove-Item -LiteralPath $candidate -Recurse -Force
    }
}

$embeddedRoot = Join-Path $outputPath "embedded-python"
$runtimeDll = Get-ChildItem -LiteralPath $embeddedRoot -Filter "python3*.dll" -File -ErrorAction SilentlyContinue | Select-Object -First 1
$runtimeComplete = (
    (Test-Path -LiteralPath (Join-Path $embeddedRoot "python.exe")) -and
    $null -ne $runtimeDll -and
    (Test-Path -LiteralPath (Join-Path $embeddedRoot "Lib\os.py"))
)
$runtimeMode = if ($runtimeComplete) { "embedded" } else { "thin-local" }
$runtimeNotice = @"
VideoSubtitle release runtime

Runtime mode: $runtimeMode

- thin-local: requires a compatible system Python environment with the packages in requirements-runtime.txt.
- embedded: includes a Python standard runtime, but optional ASR providers and model assets may still be external.
- Model assets are not included in this package.
"@
Set-Content -LiteralPath (Join-Path $outputPath "RUNTIME-NOTICE.txt") -Value $runtimeNotice -Encoding UTF8
if (-not $runtimeComplete) {
    Write-Warning "Public artifact is a thin local package; see RUNTIME-NOTICE.txt"
}

& $Python (Join-Path $scriptDir "validate_public_artifact.py") $outputPath
if ($LASTEXITCODE -ne 0) {
    throw "Public artifact secret validation failed"
}
Write-Host "Public artifact prepared: $outputPath"
