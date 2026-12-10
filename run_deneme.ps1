<#
.SYNOPSIS
  Kucuk "deneme" alt kumesinde TAM pipeline'i (birebir ayni kod ve egitim parametreleri) calistirir.

.DESCRIPTION
  - Amac: tum veriye gecmeden once hattin uctan uca calistigini kucuk bir ornekte dogrulamak.
  - run_all.ps1'i cagirir; tek farki: WorkDir = <Root>\deneme ve sinif basina kucuk ornek (-Limit).
  - -Smoke'tan FARKI: egitim parametreleri (epoch, model sayisi vb.) KUCULTULMEZ. Birebir ayni
    kod, ayni parametreler; sadece veri kucuktur. Yani tam deneyle ayni kod yolu test edilir.
  - Tam veri calismasina (work\) ve hicbir proje dosyasina DOKUNMAZ; her sey deneme\ altina yazilir.
  - Yarida kalirsa tekrar calistirinca biten adimlar + decode checkpoint'leri atlanir (run_all ile ayni).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\run_deneme.ps1
  powershell -ExecutionPolicy Bypass -File .\run_deneme.ps1 -PerClass 500
  powershell -ExecutionPolicy Bypass -File .\run_deneme.ps1 -Force          # bastan calistir
#>
param(
    [int]$PerClass = 2000,                                   # sinif basina ornek (toplam ~2*PerClass QR)
    [string]$WorkDir = ""                                    # bos ise <Root>\deneme
    # Kalan tum argumanlar ($args) run_all.ps1'e aynen gecer (-Force, -PythonExe, -Smoke, ...).
    # ValueFromRemainingArguments + @Rest KULLANILMAZ: splatting'de "-Ad" ogeleri parametre adi
    # degil konumsal deger olarak gecer (-Force -> -PythonExe'ye deger olur).
)
$ErrorActionPreference = "Stop"
$Root   = $PSScriptRoot
$RunAll = Join-Path $Root "run_all.ps1"
if (-not (Test-Path $RunAll)) { throw "run_all.ps1 bulunamadi: $RunAll" }
if (-not $WorkDir) { $WorkDir = Join-Path $Root "deneme" }
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

Write-Host ""
Write-Host "==================== DENEME ====================" -ForegroundColor Cyan
Write-Host (" Sinif basina ornek : {0}  (toplam ~{1} QR)" -f $PerClass, [int]($PerClass * 2)) -ForegroundColor Cyan
Write-Host (" Calisma klasoru    : {0}" -f $WorkDir) -ForegroundColor Cyan
Write-Host  " Kod/parametreler   : TAM deneyle ayni (kuculmez)" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

& $RunAll -WorkDir $WorkDir -Limit $PerClass @args
exit $LASTEXITCODE
