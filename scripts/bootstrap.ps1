param(
    [string]$Python310 = "C:\Users\alifa\AppData\Local\Programs\Python\Python310\python.exe"
)

$ErrorActionPreference = "Stop"

Write-Host "Bootstrap for K-JACKET software"

if (-not (Test-Path -LiteralPath $Python310)) {
    Write-Host "Python 3.10 not found at: $Python310"
    Write-Host "Use this path for open3d bootstrap when available."
} else {
    Write-Host "Python 3.10 found: $Python310"
    Write-Host "Recommended packages for the point-cloud environment: open3d, trimesh, numpy, scipy"
}

$dirs = @(
    "docs",
    "scripts",
    "data\jobs",
    "data\cache",
    "out\local_viewer"
)

foreach ($dir in $dirs) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
    }
}

Write-Host "Bootstrap directories ready."
