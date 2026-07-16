$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSCommandPath
$embedded = Join-Path $root "embedded-python"
$backend = Join-Path $embedded "backend"
$env:PYTHONPATH = $backend
$pythonExe = Join-Path $embedded "python.exe"
if (Test-Path $pythonExe) {
    & $pythonExe -m video_subtitle.main @args
} else {
    & "C:\Python314\python.exe" -m video_subtitle.main @args
}
