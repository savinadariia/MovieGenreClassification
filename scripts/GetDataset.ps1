# Requires Kaggle CLI installed and authenticated. Run from any directory.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Raw = Join-Path $Root "data/raw"
New-Item -ItemType Directory -Path $Raw -Force | Out-Null
kaggle datasets download -d neha1703/movie-genre-from-its-poster -p $Raw --unzip
if ($LASTEXITCODE -ne 0) { throw "Kaggle download failed. Download manually from the URL in README." }
$Csv = Get-ChildItem $Raw -Filter "MovieGenre.csv" -File -Recurse | Select-Object -First 1
if (-not $Csv) { throw "MovieGenre.csv not found after extraction." }
$Expected = Join-Path $Raw "MovieGenre.csv"
if ($Csv.FullName -ne $Expected) { Copy-Item $Csv.FullName $Expected -Force }
Write-Host "Dataset available at $Expected"
