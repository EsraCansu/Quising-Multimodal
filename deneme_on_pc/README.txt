DENEME KLASORU
==============

Bu klasor, tum veri setine gecmeden once hattin uctan uca calistigini KUCUK bir
ornekte dogrulamak icindir. Icerigi otomatik uretilir (interim/, processed/,
cache/, outputs/, logs/, _steps/ ...). Tam veri calismasi olan ..\work klasorune
dokunmaz.

Nasil calistirilir (proje kokunde, yani run_deneme.ps1 ile ayni yerde):

  powershell -ExecutionPolicy Bypass -File .\run_deneme.ps1

  # sinif basina ornek sayisini degistirmek icin:
  powershell -ExecutionPolicy Bypass -File .\run_deneme.ps1 -PerClass 500

  # en bastan calistirmak icin (biten adimlari da yeniden yap):
  powershell -ExecutionPolicy Bypass -File .\run_deneme.ps1 -Force

Onemli:
- Bu deneme, TAM deneyle BIREBIR AYNI kod ve parametreleri kullanir; sadece veri
  kucuktur (varsayilan: sinif basina 2000 ornek). "-Smoke" modundan farki budur.
- Deneme basarili bittiginde ayni komutu tam veride su sekilde calistirin:
      powershell -ExecutionPolicy Bypass -File .\run_all.ps1
- Bu klasorun tamamini silmek guvenlidir; bir sonraki deneme calismasinda yeniden uretilir.
