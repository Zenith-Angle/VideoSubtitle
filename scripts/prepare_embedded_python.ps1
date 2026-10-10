param(
    [string]$Python = "python",
    [string]$ReleaseDir = "release",
    [string]$EmbeddedDir = "embedded-python",
    [string]$BackendDir = "backend",
    [string]$Requirements = "requirements-runtime.txt",
    [switch]$SkipInstall,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

function Resolve-ProjectRoot {
    $scriptDir = Split-Path -Parent $PSCommandPath
    return (Resolve-Path (Join-Path $scriptDir "..")).Path
}

function Copy-DirectoryClean {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [switch]$Force
    )
    if (Test-Path $Destination) {
        if (-not $Force) {
            throw "Destination exists: $Destination. Use -Force to overwrite."
        }
        Remove-Item -LiteralPath $Destination -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Copy-Item -LiteralPath $Source -Destination $Destination -Recurse -Force
}

$projectRoot = Resolve-ProjectRoot
$releasePath = Join-Path $projectRoot $ReleaseDir
$embeddedPath = Join-Path $releasePath $EmbeddedDir
$backendPath = Join-Path $embeddedPath $BackendDir
$requirementsPath = Join-Path $projectRoot $Requirements

if (-not (Test-Path $requirementsPath)) {
    throw "requirements file not found: $requirementsPath"
}

New-Item -ItemType Directory -Force -Path $releasePath | Out-Null

$releaseFullPath = [System.IO.Path]::GetFullPath($releasePath)
$embeddedFullPath = [System.IO.Path]::GetFullPath($embeddedPath)
$releasePrefix = $releaseFullPath.TrimEnd('\') + '\'
if ($embeddedFullPath -notlike "$releasePrefix*") {
    throw "Embedded runtime must stay inside the release directory: $embeddedFullPath"
}
if (-not $SkipInstall -and $Force -and (Test-Path -LiteralPath $embeddedFullPath)) {
    Remove-Item -LiteralPath $embeddedFullPath -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $embeddedFullPath | Out-Null

$pythonExeTarget = Join-Path $embeddedPath "python.exe"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
if ($SkipInstall) {
    if (-not (Test-Path -LiteralPath $pythonExeTarget)) {
        throw "-SkipInstall requires an existing working runtime. Build without -SkipInstall first."
    }
    & $pythonExeTarget -c "import encodings, json, ssl, fastapi, uvicorn, pydantic, httpx"
    if ($LASTEXITCODE -ne 0) {
        throw "Existing Python runtime is incomplete; dependencies were preserved. Rebuild without -SkipInstall."
    }
}
else {
    $pythonCommand = Get-Command $Python -ErrorAction SilentlyContinue
    if (-not $pythonCommand -or -not (Test-Path $pythonCommand.Source)) {
        throw "Python executable not found: $Python"
    }
    $pythonExeSource = $pythonCommand.Source
    $pythonHome = Split-Path -Parent $pythonExeSource
    $pythonExeTarget = Join-Path $embeddedPath "python.exe"
    if (-not (Test-Path $pythonExeTarget)) {
        Write-Host "Copying current Python runtime to embedded-python: $pythonHome"
        Get-ChildItem -LiteralPath $pythonHome -Force | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $embeddedPath -Recurse -Force
        }
    }
    if (-not (Test-Path $pythonExeTarget)) {
        Copy-Item -LiteralPath $pythonExeSource -Destination $pythonExeTarget -Force
    }

    # The source Python installation can contain unrelated global packages and scripts.
    # Recreate these generated locations so the public runtime contains only declared
    # runtime dependencies installed below.
    $embeddedPrefix = $embeddedFullPath.TrimEnd('\') + '\'
    $generatedPythonPaths = @(
        (Join-Path $embeddedPath "Lib\site-packages"),
        (Join-Path $embeddedPath "Scripts")
    )
    foreach ($candidate in $generatedPythonPaths) {
        $candidateFullPath = [System.IO.Path]::GetFullPath($candidate)
        if ($candidateFullPath -notlike "$embeddedPrefix*") {
            throw "Refusing to clean generated Python path outside embedded runtime: $candidateFullPath"
        }
        if (Test-Path -LiteralPath $candidateFullPath) {
            Remove-Item -LiteralPath $candidateFullPath -Recurse -Force
        }
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $embeddedPath "Lib\site-packages") | Out-Null

    # Keep the portable interpreter independent from the current Windows user's
    # site-packages and environment variables. The backend path must be declared
    # here because Python ignores PYTHONPATH while an adjacent ._pth file is active.
    $isolatedPaths = @"
.
DLLs
Lib
Lib\site-packages
$BackendDir
"@
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText(
        (Join-Path $embeddedPath "python._pth"),
        $isolatedPaths + "`n",
        $utf8NoBom
    )

}

$backendFullPath = [System.IO.Path]::GetFullPath($backendPath)
$embeddedPrefix = $embeddedFullPath.TrimEnd('\') + '\'
if ($backendFullPath -notlike "$embeddedPrefix*") {
    throw "Backend source must stay inside the embedded runtime: $backendFullPath"
}
if (-not (Test-Path $backendPath)) {
    New-Item -ItemType Directory -Force -Path $backendPath | Out-Null
}
$backendPackagePath = Join-Path $backendPath "video_subtitle"
if (Test-Path $backendPackagePath) {
    Remove-Item -LiteralPath $backendPackagePath -Recurse -Force
}
Copy-Item -LiteralPath (Join-Path $projectRoot "video_subtitle") -Destination $backendPath -Recurse -Force
# Ship source, not stale bytecode of modules removed by a refactor.
$backendCaches = @(Get-ChildItem -LiteralPath $backendPackagePath -Directory -Recurse -Filter '__pycache__')
$backendCaches | ForEach-Object {
    $cacheFullPath = [System.IO.Path]::GetFullPath($_.FullName)
    if (-not $cacheFullPath.StartsWith($backendFullPath.TrimEnd('\') + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove bytecode outside backend: $cacheFullPath"
    }
    Remove-Item -LiteralPath $cacheFullPath -Recurse -Force
}
Copy-Item -LiteralPath $requirementsPath -Destination (Join-Path $backendPath "requirements-runtime.txt") -Force

$launcher = @"
`$ErrorActionPreference = "Stop"
`$root = Split-Path -Parent `$PSCommandPath
`$embedded = Join-Path `$root "$EmbeddedDir"
`$backend = Join-Path `$embedded "$BackendDir"
`$env:PYTHONPATH = `$backend
`$pythonExe = Join-Path `$embedded "python.exe"
if (Test-Path `$pythonExe) {
    & `$pythonExe -m video_subtitle.main @args
} else {
    & "python" -m video_subtitle.main @args
}
"@
[System.IO.File]::WriteAllText((Join-Path $releasePath "run-backend.ps1"), $launcher + "`n", $utf8NoBom)

$modelNote = @"
VideoSubtitle release model policy

- This build script does not copy, move, or download the models directory.
- Default model directory: release\models (relative to the application release root).
- For a portable package, place a complete models directory under release\models,
  or configure an absolute model path in config.json.
- User configuration file: release\config.json (auto-created on first run).
  If this file does not exist, the backend falls back to default settings.
"@
[System.IO.File]::WriteAllText((Join-Path $releasePath "MODELS.txt"), $modelNote + "`n", $utf8NoBom)

if (-not $SkipInstall) {
    & $pythonExeTarget -s -m ensurepip --upgrade
    if ($LASTEXITCODE -ne 0) {
        throw "Embedded Python ensurepip failed"
    }
    & $pythonExeTarget -s -m pip install -r $requirementsPath
    if ($LASTEXITCODE -ne 0) {
        throw "Embedded Python dependency installation failed"
    }
}

Write-Host "Release backend prepared: $releasePath"
Write-Host "Models were not copied. See MODELS.txt."
