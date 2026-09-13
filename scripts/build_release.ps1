param(
    [string]$Python = "python",
    [switch]$SkipInstall,
    [switch]$Force,
    [switch]$SkipFrontend,
    [switch]$SkipTauri
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $PSCommandPath
$projectRoot = (Resolve-Path (Join-Path $scriptDir "..")).Path

function Sync-FrontendRelease {
    param(
        [Parameter(Mandatory = $true)][string]$FrontendDir,
        [Parameter(Mandatory = $true)][string]$ReleaseDir
    )

    if ([string]::IsNullOrWhiteSpace($FrontendDir)) {
        throw "FrontendDir is empty"
    }
    if ([string]::IsNullOrWhiteSpace($ReleaseDir)) {
        throw "ReleaseDir is empty"
    }

    $distDir = Join-Path $FrontendDir "dist"
    if (-not (Test-Path $distDir)) {
        throw "Frontend dist not found: $distDir"
    }

    $resolvedDist = Resolve-Path -LiteralPath $distDir
    $resolvedRelease = Resolve-Path -LiteralPath $ReleaseDir
    if ($null -eq $resolvedDist -or $null -eq $resolvedRelease) {
        throw "Failed to resolve frontend dist or release directory"
    }
    $distPath = $resolvedDist.Path
    $releasePath = $resolvedRelease.Path
    $targetPath = Join-Path $releasePath "frontend"
    # release\frontend 是可再生构建产物；删除前校验目标必须仍在 release 目录内。
    $releasePrefix = $releasePath.TrimEnd('\') + '\'
    if ($targetPath -notlike "$releasePrefix*") {
        throw "Refusing to sync frontend outside release directory: $targetPath"
    }

    if (Test-Path $targetPath) {
        Remove-Item -LiteralPath $targetPath -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $targetPath | Out-Null
    Get-ChildItem -LiteralPath $distPath -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $targetPath -Recurse -Force
    }
    $iconSource = Join-Path $FrontendDir 'src-tauri/icons/icon.ico'
    if (Test-Path -LiteralPath $iconSource) {
        Copy-Item -LiteralPath $iconSource -Destination (Join-Path $releasePath 'VideoSubtitle.ico') -Force
    }
    Write-Host "Frontend dist and application icon synced to release"
}

Push-Location $projectRoot
try {
    # 1. 构建前端 + Tauri exe
    if (-not $SkipFrontend) {
        $frontendDir = Join-Path $projectRoot "frontend"
        if (Test-Path (Join-Path $frontendDir "package.json")) {
            Push-Location $frontendDir
            try {
                if (-not $SkipInstall) {
                    & npm ci
                    if ($LASTEXITCODE -ne 0) {
                        throw "npm ci failed"
                    }
                }
                if (-not $SkipTauri) {
                    Write-Host "Building frontend + Tauri exe..."
                    & npx tauri build --ci -- --locked 2>&1
                    if ($LASTEXITCODE -ne 0) {
                        throw "Tauri build failed"
                    }
                    $builtExe = Join-Path $frontendDir "src-tauri\target\release\videosubtitle.exe"
                    $releaseExe = Join-Path $projectRoot "release\VideoSubtitle.exe"
                    if (Test-Path $builtExe) {
                        Copy-Item -LiteralPath $builtExe -Destination $releaseExe -Force
                        Write-Host "VideoSubtitle.exe updated in release"
                    }
                }
                else {
                    Write-Host "Building frontend only..."
                    & npm run build 2>&1
                    if ($LASTEXITCODE -ne 0) {
                        throw "Frontend build failed"
                    }
                    Write-Host "Frontend built OK"
                }
                $releaseDir = Join-Path $projectRoot "release"
                Sync-FrontendRelease -FrontendDir $frontendDir -ReleaseDir $releaseDir
            }
            finally {
                Pop-Location
            }
        }
        else {
            Write-Warning "Frontend package.json not found, skipping frontend build"
        }
    }

    $releaseExe = Join-Path $projectRoot "release\VideoSubtitle.exe"
    if (Test-Path -LiteralPath $releaseExe) {
        $releaseHash = (Get-FileHash -LiteralPath $releaseExe -Algorithm SHA256).Hash.ToLowerInvariant()
        $checksumPath = Join-Path $projectRoot "release\VideoSubtitle.exe.sha256"
        "$releaseHash  VideoSubtitle.exe" | Set-Content -LiteralPath $checksumPath -Encoding ascii
        Write-Host "VideoSubtitle.exe checksum updated"
    }

    # 2. 检查模型
    & $Python .\scripts\check_model_assets.py --model-dir .\models --required sensevoice-optimized
    if ($LASTEXITCODE -ne 0) {
        throw "Model asset validation failed"
    }

    # 3. 准备嵌入式 Python 后端
    $prepareArgs = @(
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        ".\scripts\prepare_embedded_python.ps1",
        "-Python",
        $Python,
        "-Requirements",
        "requirements-runtime.txt"
    )
    if ($SkipInstall) {
        $prepareArgs += "-SkipInstall"
    }
    if ($Force) {
        $prepareArgs += "-Force"
    }
    & powershell @prepareArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Embedded Python preparation failed"
    }
}
finally {
    Pop-Location
}
