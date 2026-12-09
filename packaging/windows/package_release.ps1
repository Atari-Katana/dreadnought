param(
    [string]$OutDir = "dist",
    [string]$Version = "0.1.0"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Push-Location $Root
try {
    if (Test-Path "apps\infernix-launcher\web\package.json") {
        Push-Location "apps\infernix-launcher\web"
        npm ci
        npm run build
        New-Item -ItemType Directory -Force -Path "..\assets" | Out-Null
        Copy-Item -Force "dist\index.html" "..\assets\index.html"
        Pop-Location
    }

    cargo build --release --workspace --bins

    $Stage = Join-Path $OutDir "infernix-$Version-windows-x64"
    New-Item -ItemType Directory -Force -Path $Stage | Out-Null
    $Bins = @("infernix.exe", "infernix-serve.exe", "infernix-launcher.exe", "infernix-perplexity.exe", "infernix-certify.exe", "infernix-tools.exe")
    foreach ($b in $Bins) {
        Copy-Item -Force (Join-Path "target\release" $b) (Join-Path $Stage $b)
    }
    Copy-Item -Force "README.md" (Join-Path $Stage "README.md")
    Copy-Item -Recurse -Force "docs" (Join-Path $Stage "docs")

    $ZipPath = Join-Path $OutDir "infernix-$Version-windows-x64.zip"
    if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
    Compress-Archive -Path $Stage -DestinationPath $ZipPath
    Write-Host "Packaged Windows release archive: $ZipPath"
} finally {
    Pop-Location
}
