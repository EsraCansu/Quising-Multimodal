<#
.SYNOPSIS
  QR + URL quishing hattini uctan uca calistirir (pipeline.ipynb, SMOKE=False ile ayni sira).

.DESCRIPTION
  - Proje dosyalarinda HICBIR seyi degistirmez. configs/default.yaml okunur, sadece veri/calisma
    yollari bu PC'ye gore duzeltilmis bir KOPYASI <WorkDir>\run_config.yaml olarak yazilir ve
    tum adimlara --config ile verilir.
  - Olusan yeni klasorler: <Root>\.venv (Python ortami) ve <WorkDir> (varsayilan <Root>\work).
  - Her adim bitince <WorkDir>\_steps\<adim>.done yazilir; betik yarida kalirsa tekrar
    calistirildiginda biten adimlari atlar (bastan yapmak icin -Force).
  - Tum cikti <WorkDir>\logs altina da yazilir. En sonda sonuc tablosu olusturulur ve
    sonuc klasoru acilir.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\run_all.ps1
  powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Smoke            # hizli deneme (kucuk ornek)
  powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -ShowResultsOnly  # sadece sonuclari goster
#>
[CmdletBinding()]
param(
    [string]$WorkDir = "",                 # bos ise <Root>\work  (Smoke: <Root>\work_smoke)
    [string]$PythonExe = "",               # venv olusturmak icin kullanilacak python (bos: py -3.11 / python)
    [string]$TorchIndexUrl = "",           # bos: GPU varsa cu128, yoksa cpu wheel
    [int]$Seed = 42,
    [int]$DecodeWorkers = 15,
    [string]$ImgModel = "cnn3",            # fuzyon icin goruntu modeli
    [string]$UrlModel = "bert_tiny",       # fuzyon icin URL modeli
    [switch]$Smoke,                        # notebook'taki SMOKE=True ile ayni (sadece hatti dogrular)
    [int]$SmokeN = 3000,
    [int]$Limit = 0,                       # >0 ise: sinif basina N ornekle TAM pipeline (parametreler kuculmez) - deneme icin

    [switch]$SkipInstall,                  # venv/pip kurulumunu atla
    [switch]$NoVenv,                       # venv kullanma, verilen/sistem python'u kullan
    [switch]$Force,                        # biten adimlari da yeniden calistir
    [switch]$ShowResultsOnly               # hic egitim yapma, sadece sonuc ozetini uret/goster
)

$ErrorActionPreference = "Stop"
$Root  = $PSScriptRoot
$Codes = Join-Path $Root "codes"
if (-not (Test-Path (Join-Path $Codes "configs\default.yaml"))) {
    throw "codes\configs\default.yaml bulunamadi. Bu betik proje kok klasorunde (codes\ ile ayni yerde) olmali: $Root"
}
if (-not $WorkDir) { $WorkDir = Join-Path $Root ($(if ($Smoke) { "work_smoke" } else { "work" })) }
$WorkDir  = [IO.Path]::GetFullPath($WorkDir)
$LogDir   = Join-Path $WorkDir "logs"
$StateDir = Join-Path $WorkDir "_steps"
New-Item -ItemType Directory -Force -Path $WorkDir, $LogDir, $StateDir | Out-Null
$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$MainLog  = Join-Path $LogDir "run_$RunStamp.log"

function Write-Info([string]$msg, [string]$color = "Cyan") {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
    Write-Host $line -ForegroundColor $color
    Add-Content -Path $MainLog -Value $line -Encoding UTF8
}

function Fmt([TimeSpan]$t) { "{0:00}:{1:00}:{2:00}" -f [int][Math]::Floor($t.TotalHours), $t.Minutes, $t.Seconds }

# ---------------------------------------------------------------- 1. Python ortami
function Resolve-BasePython {
    if ($PythonExe) { return ,@($PythonExe) }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in "3.11", "3.12", "3.10") {
            $ok = $false
            try { $ErrorActionPreference = "Continue"; & py "-$v" -c "import sys" 2>$null | Out-Null; $ok = ($LASTEXITCODE -eq 0) } catch { } finally { $ErrorActionPreference = "Stop" }
            if ($ok) { return ,@("py", "-$v") }
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) { return ,@("python") }
    throw "Python bulunamadi. Python 3.11 kurun (https://www.python.org/downloads/) veya -PythonExe ile yol verin."
}

$VenvDir = Join-Path $Root ".venv"
if ($NoVenv) {
    $base = Resolve-BasePython
    if ($base.Count -gt 1) { throw "-NoVenv ile -PythonExe <python.exe yolu> verin." }
    $Py = $base[0]
} else {
    $Py = Join-Path $VenvDir "Scripts\python.exe"
    if (-not (Test-Path $Py)) {
        if ($ShowResultsOnly) { throw ".venv yok; once betigi normal calistirin." }
        $base = Resolve-BasePython
        Write-Info "Sanal ortam olusturuluyor: $VenvDir  (python: $($base -join ' '))"
        $exe = $base[0]; $rest = @(); if ($base.Count -gt 1) { $rest = $base[1..($base.Count - 1)] }
        & $exe @rest -m venv $VenvDir
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Py)) { throw "venv olusturulamadi." }
    }
}
$pyver = & $Py -c "import sys; print('%d.%d' % sys.version_info[:2])"
Write-Info "Python: $Py  (surum $pyver)"
if ($pyver -notin @("3.10", "3.11", "3.12")) {
    Write-Info "UYARI: Proje Python 3.10-3.12 icin yazildi (3.11 onerilir). Mevcut: $pyver" "Yellow"
}

$hasGpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if (-not $SkipInstall -and -not $ShowResultsOnly) {
    $marker = Join-Path $StateDir "pip_install.done"
    if ($Force -or -not (Test-Path $marker)) {
        if (-not $TorchIndexUrl) {
            $TorchIndexUrl = if ($hasGpu) { "https://download.pytorch.org/whl/cu128" } else { "https://download.pytorch.org/whl/cpu" }
        }
        Write-Info "pip guncelleniyor ve paketler kuruluyor (torch index: $TorchIndexUrl)"
        & $Py -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "pip guncellenemedi" }
        & $Py -m pip install torch torchvision --index-url $TorchIndexUrl
        if ($LASTEXITCODE -ne 0) { throw "torch kurulamadi. -TorchIndexUrl ile baska bir CUDA surumu deneyin (orn. .../whl/cu126)." }
        & $Py -m pip install -r (Join-Path $Codes "requirements.txt")
        if ($LASTEXITCODE -ne 0) { throw "requirements.txt kurulamadi" }
        & $Py -m pip freeze | Out-File -FilePath (Join-Path $WorkDir "requirements.lock") -Encoding utf8
        Set-Content -Path $marker -Value (Get-Date).ToString("s")
    } else {
        Write-Info "Paketler daha once kurulmus (atlaniyor; yeniden kurmak icin -Force)."
    }
}

function Test-Cuda {
    $ok = ""
    try { $ErrorActionPreference = "Continue"; $ok = & $Py -c "import torch; print(torch.cuda.is_available())" 2>$null } catch { } finally { $ErrorActionPreference = "Stop" }
    return ("$ok".Trim() -eq "True")
}

$cudaOk = Test-Cuda
if (-not $cudaOk -and $hasGpu -and -not $SkipInstall -and -not $ShowResultsOnly) {
    # GPU var ama kurulu torch CPU-only (orn. +cpu wheel): dogru CUDA wheel'i ile yeniden kur.
    # Tam veri kosusu CPU'da pratik degildir; bu onarim marker'a bakmaksizin calisir.
    $idx = if ($TorchIndexUrl) { $TorchIndexUrl } else { "https://download.pytorch.org/whl/cu128" }
    Write-Info "GPU bulundu fakat torch CUDA goremiyor; CUDA'li torch yeniden kuruluyor (index: $idx)" "Yellow"
    & $Py -m pip install --upgrade --force-reinstall torch torchvision --index-url $idx
    if ($LASTEXITCODE -ne 0) { Write-Info "CUDA'li torch kurulumu basarisiz; -TorchIndexUrl ile baska CUDA surumu verin (orn. .../whl/cu126)." "Red" }
    $cudaOk = Test-Cuda
}
if (-not $cudaOk) {
    Write-Info "UYARI: PyTorch CUDA goremiyor -> egitim CPU'da cok yavas olur. NVIDIA surucusunu ve torch CUDA wheel'ini kontrol edin." "Yellow"
} else {
    Write-Info "CUDA kullanilabilir." "Green"
}

# ---------------------------------------------------------------- 2. Calisma config'i (default.yaml'in kopyasi)
$RawQr  = Join-Path $Root "qr_codes"
$RawCsv = Join-Path $Root "URL_DATASET_STRING_ONLY\url_benign_malicious_file.csv"
foreach ($f in @((Join-Path $RawQr "QR_All_benign.zip"), (Join-Path $RawQr "QR_All_Malicious.zip"), $RawCsv)) {
    if (-not (Test-Path $f)) { throw "Veri dosyasi bulunamadi: $f" }
}
function To-Yaml([string]$p) { "'" + ($p -replace '\\', '/').Replace("'", "''") + "'" }

$cfgText = [IO.File]::ReadAllText((Join-Path $Codes "configs\default.yaml"))
$cfgText = [regex]::Replace($cfgText, '(?m)^(\s*raw_qr:)[^\r\n]*',      { param($m) "$($m.Groups[1].Value) $(To-Yaml $RawQr)" })
$cfgText = [regex]::Replace($cfgText, '(?m)^(\s*raw_url_csv:)[^\r\n]*', { param($m) "$($m.Groups[1].Value) $(To-Yaml $RawCsv)" })
$cfgText = [regex]::Replace($cfgText, '(?m)^(\s*work:)[^\r\n]*',        { param($m) "$($m.Groups[1].Value) $(To-Yaml $WorkDir)" })
$RunCfg = Join-Path $WorkDir "run_config.yaml"
[IO.File]::WriteAllText($RunCfg, $cfgText, (New-Object System.Text.UTF8Encoding($false)))
Write-Info "Calisma config'i: $RunCfg"
Write-Info "  raw_qr=$RawQr"
Write-Info "  raw_url_csv=$RawCsv"
Write-Info "  work=$WorkDir"

$env:QUISHING_WORK    = ($WorkDir -replace '\\', '/')
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8       = "1"

# ---------------------------------------------------------------- 3. Adimlar
function Invoke-Step([string]$Id, [string]$Title, [string]$Module, [object[]]$StepArgs = @()) {
    $marker = Join-Path $StateDir "$Id.done"
    if (-not $Force -and (Test-Path $marker)) { Write-Info "ATLA  [$Id] $Title (daha once tamamlandi)" "DarkGray"; return }
    $argList = @("-m", $Module) + @($StepArgs | ForEach-Object { "$_" }) + @("--config", $RunCfg)
    $stepLog = Join-Path $LogDir "$Id.log"
    Write-Info ("=" * 70)
    Write-Info "BASLA [$Id] $Title"
    Write-Info "  > python $($argList -join ' ')"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    Push-Location $Codes
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try {
        & $Py @argList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $stepLog
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
        Pop-Location
    }
    $sw.Stop()
    if ($code -ne 0) {
        Write-Info "HATA  [$Id] cikis kodu $code  (log: $stepLog)" "Red"
        Write-Info "Sorunu giderip betigi tekrar calistirin; tamamlanan adimlar atlanir." "Red"
        exit $code
    }
    Set-Content -Path $marker -Value (Get-Date).ToString("s")
    Write-Info "BITTI [$Id] $Title  ($(Fmt $sw.Elapsed))" "Green"
}

$total = [Diagnostics.Stopwatch]::StartNew()
if (-not $ShowResultsOnly) {
    if (-not $Smoke) {
        $drive = [IO.Path]::GetPathRoot($WorkDir)
        $free = (Get-PSDrive -Name $drive.Substring(0, 1)).Free / 1GB
        if ($free -lt 70) {
            Write-Info ("UYARI: {0} surucusunde {1:N0} GB bos alan var; goruntu onbellegi tek basina ~47.5 GB." -f $drive, $free) "Yellow"
        }
    }

    $sImg = @(); $sUrl = @(); $sChk = @(); $sB = @(); $sRob = @("--subset", 20000)
    if ($Smoke) {
        $sImg = @("--max-train", 1500, "--max-epochs", 2, "--workers", 0)
        $sUrl = @("--max-train", 1500, "--epochs", 1)
        $sChk = @("--shuffle-n", 1500)
        $sB   = @("--B", 100)
        $sRob = @("--subset", 400, "--workers", 4)
        Write-Info "SMOKE modu: sinif basina $SmokeN ornek. Sonuclar RAPORLANMAZ, sadece hat dogrulanir." "Yellow"
    }

    $sLimit = @(); if ($Smoke) { $sLimit = @("--limit", $SmokeN) } elseif ($Limit -gt 0) { $sLimit = @("--limit", $Limit) }
    if (-not $Smoke -and $Limit -gt 0) { Write-Info "DENEME modu: sinif basina $Limit ornek, TAM pipeline/parametreler. Cikti: $WorkDir" "Yellow" }
    $dw = $DecodeWorkers; if ($Smoke) { $dw = 4 }

    # 0. Ortam
    Invoke-Step "00_check_env"   "Ortam kontrolu"                       "scripts.check_env"
    # 1. Veri hazirlama
    if (-not $Smoke) {
    Invoke-Step "01_audit"       "Ham veri denetimi"                    "scripts.00_audit" }
    Invoke-Step "02_index"       "Indeks (sample_id, zip uyesi)"        "scripts.01_index"          $sLimit
    Invoke-Step "03_decode"      "QR decode (uzun surer)"               "scripts.02_decode"         @("--workers", $dw)
    Invoke-Step "04_build"       "URL sutunlari + dedup"                "scripts.03_build"
    Invoke-Step "05_split"       "eTLD+1 grup bolme"                    "scripts.06_split"          @("--seed", $Seed)
    Invoke-Step "06_cache"       "Goruntu onbellegi (~47.5 GB)"         "scripts.07_cache_images"   @("--size", 224)
    # 2. Egitim oncesi kontroller
    Invoke-Step "07_checks"      "Egitim oncesi kontroller"             "scripts.08_checks"         $sChk
    # 3. E1 goruntu / E2 URL modelleri
    Invoke-Step "08_img_$ImgModel" "E1 goruntu modeli: $ImgModel"       "src.train.image"           (@("--model", $ImgModel, "--seed", $Seed) + $sImg)
    $k4 = @($ImgModel)
    if (-not $Smoke) {
        foreach ($m in @("cnn3", "mnv3s", "effb0")) {
            if ($m -eq $ImgModel) { continue }
            Invoke-Step "08_img_$m" "E1 goruntu modeli: $m"             "src.train.image"           @("--model", $m, "--seed", $Seed)
            $k4 += $m
        }
    }
    Invoke-Step "09_tfidf_lr"    "E2 TF-IDF + LR"                       "src.train.tfidf_lr"        @("--seed", $Seed)
    Invoke-Step "10_url_$UrlModel" "E2 URL modeli: $UrlModel"           "src.train.url"             (@("--model", $UrlModel, "--seed", $Seed) + $sUrl)
    # 4. K1-K4 kisayol kontrolleri
    Invoke-Step "11_controls"    "K1/K2/K4 kisayol kontrolleri"         "src.train.controls"        (@("--seed", $Seed, "--k4-models") + $k4)
    Invoke-Step "12_url_k3"      "K3 semasiz URL ($UrlModel)"           "src.train.url"             (@("--model", $UrlModel, "--seed", $Seed, "--column", "url_noscheme") + $sUrl)
    # 5. E3/E6 fuzyon + bootstrap
    Invoke-Step "13_fusion"      "E3/E6 fuzyon"                         "src.fusion.run"            @("--img", $ImgModel, "--url", $UrlModel, "--seed", $Seed)
    Invoke-Step "14_bootstrap"   "Bootstrap %95 GA"                     "src.eval.bootstrap"        (@("--img", $ImgModel, "--url", $UrlModel, "--fusion", "soft_voting", "--seed", $Seed) + $sB)
    # 6. E4 rastgele bolme
    Invoke-Step "15_tfidf_rand"  "E4 rastgele bolme (alan adi sizintisi)" "src.train.tfidf_lr"      @("--split", "random", "--seed", $Seed)
    # 7. E5 bozulma dayanikliligi
    Invoke-Step "16_robustness"  "E5 bozulma dayanikliligi"             "src.robustness.run"        (@("--img", $ImgModel, "--url", $UrlModel, "--seed", $Seed) + $sRob)
}

# ---------------------------------------------------------------- 4. Sonuc ozeti
$Outputs = Join-Path $WorkDir "outputs"
$SumPy   = Join-Path $WorkDir "_summarize_results.py"
@'
import json, sys
from pathlib import Path
import pandas as pd

out, seed = Path(sys.argv[1]), sys.argv[2]
M = out / "metrics"
cols = ["accuracy", "precision", "recall", "f1", "pr_auc", "fpr", "macro_f1"]
rows = []
def add(name, block):
    t = (block or {}).get("test", {})
    for tau in ("tau_0.5", "tau_star"):
        if tau in t and isinstance(t[tau], dict):
            rows.append({"model": name, "threshold": tau, **{c: t[tau].get(c) for c in cols}})
for f in sorted(M.glob(f"*_s{seed}.json")):
    if f.stem.startswith(("bootstrap_", "pretrain_checks", "controls_")):
        continue
    try:
        j = json.loads(f.read_text(encoding="utf-8"))
    except Exception as e:
        print("okunamadi:", f, e); continue
    if "test" in j: add(f.stem, j)
    for k in ("soft_voting", "mlp", "lr_stacker"):
        if isinstance(j.get(k), dict): add(f"{f.stem}:{k}", j[k])

pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
if rows:
    df = pd.DataFrame(rows)
    df.to_csv(out / "results_summary.csv", index=False)
    print("\n=== TEST METRIKLERI (results_summary.csv) ===")
    print(df.round(4).to_string(index=False))
else:
    print("Henuz metrik dosyasi yok:", M)

for f in sorted(M.glob(f"bootstrap_*_s{seed}.json")):
    print(f"\n=== {f.name} ===\n" + f.read_text(encoding="utf-8")[:4000])
for name in ("random_split_domain_leak.json", "dedup_log.json"):
    f = out / name
    if f.exists(): print(f"\n=== {name} ===\n" + f.read_text(encoding="utf-8")[:2000])
for f in sorted(M.glob("e5_*.csv")):
    print(f"\n=== {f.name} ===\n" + pd.read_csv(f).round(4).to_string(index=False))
'@ | Set-Content -Path $SumPy -Encoding UTF8

if (Test-Path $Outputs) {
    Write-Info ("=" * 70)
    Write-Info "SONUC OZETI"
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $Py $SumPy $Outputs $Seed 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Outputs "results_summary.txt")
    $ErrorActionPreference = $prevEap

    Write-Host ""
    Write-Info "Sonuclarin yeri:" "Green"
    Write-Info "  Ozet tablo     : $(Join-Path $Outputs 'results_summary.csv')  (+ results_summary.txt)" "Green"
    Write-Info "  Metrikler      : $(Join-Path $Outputs 'metrics')   (*.json, e5_*.csv, bootstrap_*.json)" "Green"
    Write-Info "  Modeller       : $(Join-Path $Outputs 'ckpt')      (goruntu: *.pt, URL: <model>_s$Seed\best)" "Green"
    Write-Info "  Tahminler      : $(Join-Path $Outputs 'preds')     (*.parquet)" "Green"
    Write-Info "  Grafikler      : $(Join-Path $Outputs 'figures')   (qr_grid.png, e5_curves.png)" "Green"
    Write-Info "  Loglar         : $LogDir" "Green"
    Write-Info "  TensorBoard    : `"$Py`" -m tensorboard.main --logdir `"$(Join-Path $Outputs 'tb')`"" "Green"
    try { Start-Process explorer.exe $Outputs } catch { }
} else {
    Write-Info "Cikti klasoru yok: $Outputs" "Yellow"
}
$total.Stop()
Write-Info "Toplam sure: $(Fmt $total.Elapsed)" "Green"
