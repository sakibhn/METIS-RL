# Zip the code (no runs/, no data) for upload to Google Drive: MyDrive/METIS-RL/
# Usage (PowerShell, from the project root):  .\tools\pack_for_colab.ps1
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "dist\METIS-RL-code.zip"
New-Item -ItemType Directory -Force (Join-Path $root "dist") | Out-Null
$items = @("iotsec", "configs", "scripts", "tests", "docs", "parked", "METIS-RL.ipynb", "requirements.txt", "README.md", "CLAUDE.md", ".gitignore") |
    ForEach-Object { Join-Path $root $_ } | Where-Object { Test-Path $_ }
if (Test-Path $out) { Remove-Item $out }
Compress-Archive -Path $items -DestinationPath $out
Write-Host "wrote $out  -> unzip into MyDrive/METIS-RL/ (keep data in MyDrive/METIS-RL/data/raw/)"
