$ErrorActionPreference = "Stop"

$condaExe = Join-Path $env:USERPROFILE "anaconda3\Scripts\conda.exe"

if (-not (Test-Path -LiteralPath $condaExe)) {
    throw "Conda est introuvable à l'emplacement attendu : $condaExe"
}

Write-Host "Lancement de TouNum Vision Lab avec l'environnement tounum-tf210..."
& $condaExe run --no-capture-output -n tounum-tf210 python -m demo.server
