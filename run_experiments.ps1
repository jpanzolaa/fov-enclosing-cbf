# Ejecuta en lote los mundos de webots_replica\worlds y reúne resultados.
# Uso: powershell -ExecutionPolicy Bypass -File run_experiments.ps1 [-Pattern "*_E*"]  (Windows no distingue mayúsculas)
param([string]$Pattern = "*.wbt")
$cands = @("C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe",
           "C:\Program Files\Webots\msys64\mingw64\bin\webots.exe",
           "$env:LOCALAPPDATA\Programs\Webots\msys64\ucrt64\bin\webots.exe",
           "$env:LOCALAPPDATA\Programs\Webots\msys64\mingw64\bin\webots.exe")
$webots = $cands | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $webots) { Write-Error "No encuentro webots.exe"; exit 1 }
$py = "$env:USERPROFILE\venvs\webots_replica\Scripts\python.exe"
if (Test-Path $py) { $env:PATH = (Split-Path $py) + ";" + $env:PATH } else { $py = "python" }
$env:PYTHONUTF8 = "1"
$env:FORMATION_AUTOQUIT = "1"
Get-ChildItem "$PSScriptRoot\worlds\$Pattern" | ForEach-Object {
  Write-Host "== $($_.Name)"
  & $webots --mode=fast --minimize --batch --stdout --stderr $_.FullName
}
Remove-Item Env:FORMATION_AUTOQUIT
& $py "$PSScriptRoot\planner\collect_results.py"
