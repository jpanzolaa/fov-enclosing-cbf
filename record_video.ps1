# Graba los fotogramas del video complementario (vista 3D + cámaras) en video_frames\<mundo>\ y los comprime en zip.
# Uso: powershell -ExecutionPolicy Bypass -File record_video.ps1 [-Worlds "formation_none","formation_E"]
param([string[]]$Worlds = @("formation_none", "formation_A", "formation_E", "exp_delayP_E_tau5"))
$cands = @("C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe",
           "C:\Program Files\Webots\msys64\mingw64\bin\webots.exe",
           "$env:LOCALAPPDATA\Programs\Webots\msys64\ucrt64\bin\webots.exe",
           "$env:LOCALAPPDATA\Programs\Webots\msys64\mingw64\bin\webots.exe")
$webots = $cands | Where-Object { Test-Path $_ } | Select-Object -First 1
$py = "$env:USERPROFILE\venvs\webots_replica\Scripts\python.exe"
if (Test-Path $py) { $env:PATH = (Split-Path $py) + ";" + $env:PATH }
$env:PYTHONUTF8 = "1"
$env:FORMATION_AUTOQUIT = "1"
foreach ($w in $Worlds) {
  $dir = "$PSScriptRoot\video_frames\$w"
  if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
  $env:FORMATION_VIDEO = $dir
  Write-Host "== $w"
  & $webots --mode=realtime --batch --stdout --stderr "$PSScriptRoot\worlds\$w.wbt"
  Compress-Archive -Path "$dir\*" -DestinationPath "$PSScriptRoot\video_frames\$w.zip" -Force
}
Remove-Item Env:FORMATION_VIDEO
Remove-Item Env:FORMATION_AUTOQUIT
