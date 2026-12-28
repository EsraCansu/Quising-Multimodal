# Deney ayrıntıları: parametreler, veri işlemleri, füzyon ve kalibrasyon

Bu dosya final koşusunun (seed 42, `run_all.ps1 -Seeds 42 -AugVariant`) tüm ayarlarını ve kararlarını tek yerde toplar.
Değerler [codes/configs/default.yaml](codes/configs/default.yaml) dosyasından ve [results/metrics/](results/metrics/) altındaki çıktılardan alınmıştır.
Sonuç tabloları için [README.md](README.md), ayrıntılı tartışma için rapora bakın.

---

## 1. Genel ayarlar

| Ayar | Değer | Not |
|---|---|---|
| Seed | **42** | Bölme, model eğitimi, bootstrap ve bozulma deneyleri aynı seed ile. Config'te `seeds: [42, 43, 44]` duruyor ama koşu `-Seeds 42` ile tek seed yapıldı. |
| Pozitif sınıf | 1 = malicious (zararlı) | |
| Donanım | NVIDIA RTX 3060 12 GB, Intel i7-11700, 32 GB RAM | |
| Karışık hassasiyet (AMP) | açık (yalnızca CUDA) | |
| Deterministik mod | açık | cuDNN deterministik |
| `class_weight` | yok | Sınıflar zaten dengeye yakın (%58,5 zararlı) |
| `train_fraction` | 1.0 | Tüm eğitim verisi kullanıldı |

## 2. Veri hazırlama: ne yaptık, ne sildik?

### 2.1 Sayılar

| Adım | Sayı |
|---|---|
| ZIP'lerdeki QR PNG | 1,005,738 (benign 429,976 · malicious 575,762) |
| QR çözme başarısı | %100 (OpenCV → WeChat → zxing-cpp sırasıyla denendi) |
| Çözülen URL = CSV'deki URL | 1,005,674 birebir + 24 bozuk karakter (mojibake) düzeltmesinden sonra |
| Uyuşmayan (mismatch), **atıldı** | 40 |
| Aynı URL'nin iki farklı etiketi olan anahtar, **atıldı** | 60 anahtar (bu anahtarlara ait tüm satırlar) |
| Normalize URL'ye göre tekrar eden satırlar, **atıldı** | her URL'den yalnızca biri tutuldu |
| **Son veri** | **984,556 çift** (benign 429,558 · malicious 554,998) |

Ek düzeltme: benign ZIP'te hem benign hem malicious klasörü var ve dosya adları çakışıyor. Bu yüzden PNG ile CSV satırı `(klasör, dosya adı)` ikilisiyle eşleştirildi, yalnızca dosya adıyla değil.

### 2.2 "http" eklendi mi, şemasız URL'ler silindi mi?

**Hiçbir URL şeması (http/https) olmadığı için silinmedi.** Bunun yerine her URL'den üç farklı sütun üretildi:

| Sütun | Ne yapıldı | Nerede kullanıldı |
|---|---|---|
| `url_model` | Şeması yoksa başına **`http://` eklendi**; şeması varsa (http, https, ftp…) dokunulmadı. | Ana URL modellerinin girdisi (TF-IDF + LR, BERT-Tiny) |
| `url_noscheme` | `url_model`'deki şema **tamamen silindi** (`http://`, `https://`). | Yalnızca K3 kontrol deneyi |
| `url_norm` | Küçük harf, `:80`/`:443` ve sondaki `/` silinir | Yalnızca tekrar ayıklama (dedup) anahtarı; model girdisi değil |

**Neden?** Ham veride şema varlığı sınıfla çok güçlü ilişkili; bu veri toplama sürecinden gelen bir artefakt:

| | Şemasız URL oranı | https oranı | http oranı |
|---|---|---|---|
| Benign | %91,4 (392,898) | %3,3 | %5,3 |
| Malicious | %37,4 (215,442) | %22,0 | %40,6 |

Yalnızca "şema var mı?" bilgisiyle ROC-AUC ≈ 0,77–0,80 elde edilebiliyor. `http://` eklemek bu farkı azaltır: eklenen `http://` ile zaten var olan `http://` ayırt edilemez. Ama https farkı kalır. Bu yüzden K3 deneyinde şema tamamen silinip BERT-Tiny yeniden eğitildi. Sonuç F1 0,977 → 0,975, PR-AUC 0,998 → 0,997 oldu. Yani **URL modeli şemaya dayanmıyor.**

**Görüntü tarafında durum farklı:** QR kod ham URL'yi kodlar, biz görüntüye `http://` ekleyemeyiz. Görüntü modelleri şemanın varlığını QR bitlerinden okuyabiliyor. K3-img kontrolü bunu gösteriyor: CNN3 skoru şema varlığını ROC 0,945 ile tahmin ediyor (gerçek etiketi 0,895 ile). Şemasız örneklerde CNN3'ün ROC'u 0,787'ye düşüyor.

### 2.3 Bölme (split)

| Ayar | Değer |
|---|---|
| Yöntem | `StratifiedGroupKFold`, 10 kat, grup = kayıtlı alan adı (eTLD+1) |
| Katlar | test = kat 0, val_A = kat 1, val_B = kat 2, train = kalan 7 kat |
| Büyük alan adları | ≥ 5,000 örnekli alan adları yalnızca train'e konur (veri atılmaz) |
| Boyutlar | train 709,199 · val_A 91,783 · val_B 91,783 · test 91,791 |
| Kimin ne için kullandığı | **val_A**: early stopping, C seçimi, temperature, w, eşikler · **val_B**: yalnızca stacker (MLP, LR) eğitimi · **test**: hiçbir seçimde kullanılmaz, yalnızca son rapor |
| E4 (karşılaştırma) | Rastgele tabakalı bölme: test alan adlarının %41,3'ü train'de de var |

## 3. Görüntü ön işleme

| Ayar | Değer |
|---|---|
| Boyut | **224 × 224** |
| Kanal | 1 (gri). ImageNet modelleri için 3 kanala kopyalanır ve ImageNet mean/std ile normalize edilir |
| Yeniden boyutlandırma | `cv2.INTER_AREA` |
| CNN3 normalizasyonu | train'den örneklenen 20,000 görüntünün mean/std değeri |
| Depolama | memmap önbellek (uint8, ~47,5 GB) |

## 4. Model hiperparametreleri

### 4.1 Görüntü modelleri

| | CNN3 | MobileNetV3-Small | EfficientNet-B0 |
|---|---|---|---|
| Başlangıç ağırlığı | rastgele (sıfırdan) | ImageNet (IMAGENET1K_V1) | ImageNet (IMAGENET1K_V1) |
| Mimari | 3 blok Conv3×3 + BN + ReLU + MaxPool, filtre 32/64/128, GAP, Dropout, Linear | son katman → 1 çıkış | son katman → 1 çıkış |
| Optimizer | AdamW | AdamW | AdamW |
| **Learning rate** | **1e-3** | **1e-4** | **1e-4** |
| Weight decay | 1e-4 | 0.05 | 0.05 |
| **Dropout** | **0.5** | **0.4** | **0.4** |
| Label smoothing | 0 | 0.1 | 0.1 |
| LR zamanlayıcı | cosine | cosine + 1 epoch warmup | cosine + 1 epoch warmup |
| Batch | 64 | 64 | 64 |
| Maks. epoch | 15 | 10 | 10 |
| Early stopping | val_A PR-AUC, sabır 3, min_delta 1e-4 | sabır 2 | sabır 2 |
| Kayıp | BCEWithLogits | BCEWithLogits | BCEWithLogits |
| Çalışan / en iyi epoch | 15 / 15 | 6 / 4 | 7 / 5 |
| Eğitim süresi | 8,401 s | 2,991 s | 8,990 s |

Label smoothing ikili olarak uygulanır: 1 → 1 − ε/2, 0 → ε/2. Böylece karar sınırı 0,5'te kalır.

### 4.2 URL modelleri

| | TF-IDF + Logistic Regression | BERT-Tiny |
|---|---|---|
| Girdi | `url_model` | `url_model` (K3: `url_noscheme`) |
| Özellik / model | karakter 3–5-gram, `min_df` 3, en çok 500,000 özellik, sublinear tf, küçük harfe çevirme yok | `prajjwal1/bert-tiny` (2 katman, 128 gizli boyut) |
| Optimizasyon | solver saga, max_iter 2000 | AdamW (HF Trainer), **lr 5e-5**, weight decay 0.01 |
| Seçilen parametre | **C = 30** (ızgara 0.1, 1, 10, 30, 100; val_A PR-AUC ile) | — |
| LR zamanlayıcı | — | linear, warmup oranı 0.06 |
| Batch / epoch | — | 32 / en çok 5 |
| Maks. token | — | 128 |
| Label smoothing | — | 0.05 |
| Early stopping | — | val_A PR-AUC, sabır 1, en iyi checkpoint geri yüklenir |
| Eğitim süresi | 905 s | 2,007 s |

### 4.3 Füzyon

| Ayar | Değer |
|---|---|
| Kalibrasyon | temperature scaling (val_A'da NLL minimizasyonu), ECE 15 kutu |
| Soft voting | w ızgarası 0, 0.05, …, 1; val_A PR-AUC ile seçilir; eşitlikte küçük w |
| MLP | 2 → 16 → 1, ReLU, dropout 0.1, Adam lr 1e-3, wd 1e-4, batch 256, en çok 50 epoch |
| MLP eğitimi | val_B'de; val_B'nin %10'u iç doğrulama, iç doğrulama kaybı 8 epoch düşmezse durur |
| LR stacker | `LogisticRegression(max_iter=1000)`, val_B'de |

## 5. Data augmentation yaptık mı?

**Ana deneyde hayır, ek bir varyant deneyde evet.**

- **Ana modeller (CNN3, MobileNetV3, EfficientNet-B0): augmentation kapalı.** İki nedeni var. (1) Nejati et al. [2] ile karşılaştırılabilirlik. (2) E5 deneyi "temiz veriyle eğit, bozulmuş veriyle test et" sorusunu soruyor. Eğitimde blur kullanırsak bu soru anlamını kaybeder.
- **Varyant (`-AugVariant`): `cnn3_aug`, `mnv3s_aug`, `effb0_aug`.** Aynı modeller augmentation açık olarak yeniden eğitildi.
- Augmentation **yalnızca train kümesine**, bölmeden **sonra**, her epoch'ta **anlık (online)** uygulanır. Diske yeni görüntü yazılmaz, veri sayısı artmaz. val_A, val_B ve test her zaman temizdir.
- **Yalnızca QR içeriğini koruyan** dönüşümler kullanıldı. Ayna ve döndürme yok, çünkü QR kod okunamaz hale gelir.

| Dönüşüm | Olasılık | Aralık |
|---|---|---|
| Ölçek + kaydırma | 0.5 | ölçek 0.90–1.0, kaydırma ±%3 (beyaz kenar bölgesi içinde kalır, modül kesilmez) |
| Gaussian blur | 0.3 | σ 0.2–0.8 |
| Kontrast / parlaklık | 0.5 | kontrast ±%15, parlaklık ±0.08 |
| Gaussian gürültü | 0.3 | σ 0–0.03 |

**Etkisi:** Temiz testte CNN3 F1 0,841 → 0,821 oldu, yani yaklaşık 2 puan kayıp. Ama bozulmalara karşı dayanıklılık çok arttı. Blur σ = 1'de F1 0,04 → 0,76, küçültme 0,75'te 0,06 → 0,77 oldu. Önceden eğitilmiş modellerde temiz test sonucu neredeyse değişmedi (MobileNetV3 0,862 → 0,862, EfficientNet 0,883 → 0,880).

## 6. Hangi model hangi metrikle seçildi / durduruldu?

| Bileşen | Seçim veya durdurma metriği | Hangi kümede |
|---|---|---|
| CNN3, MobileNetV3, EfficientNet-B0 | **PR-AUC** (early stopping + en iyi checkpoint; eşitlikte düşük val kaybı) | val_A |
| TF-IDF + LR | **PR-AUC** (C seçimi) | val_A |
| BERT-Tiny | **PR-AUC** (`metric_for_best_model`, early stopping) | val_A |
| Temperature T | **NLL** (log-loss) | val_A |
| Soft voting ağırlığı w | **PR-AUC** | val_A |
| MLP stacker | **BCE kaybı** (iç doğrulama, %10) | val_B |
| LR stacker | log-loss (sklearn varsayılanı) | val_B |
| τ\* (tau_tuned) | **max F1** | val_A |
| τ_fpr | en düşük eşik, **FPR ≤ %1** olacak şekilde | val_A |
| Füzyon anlamlılığı | **ΔF1 ve ΔPR-AUC**, alan adı bootstrap B = 1000, %95 güven aralığı | test (yalnızca rapor, seçim değil) |

**Neden PR-AUC?** Eşikten bağımsızdır ve sınıf dengesizliğine accuracy veya ROC-AUC'den daha duyarlıdır. Güvenlik açısından önemli olan "alarmların ne kadarı gerçek saldırı" sorusunu tüm eşiklerde ölçer.

## 7. Late fusion nasıl yapıldı?

Füzyon karar düzeyindedir (late fusion). Modeller ayrı ayrı eğitilir, her örnek için birer **logit** üretir: z_img (görüntü) ve z_url (URL). Füzyon bu iki sayıyı birleştirir. Bu çalışmada görüntü modeli CNN3, URL modeli BERT-Tiny'dir.

1. **Kalibrasyon (val_A):** z_img / T_img ve z_url / T_url (bkz. Bölüm 9).
2. **Weighted soft voting (val_A):** p = w · p_img + (1 − w) · p_url. w, 0'dan 1'e 0.05 adımla denenir; val_A PR-AUC'yi en yükselten w seçilir.
3. **MLP stacker (val_B):** girdi iki kalibre logit [z_img/T_img, z_url/T_url]. Ağ: Linear(2→16) → ReLU → Dropout(0.1) → Linear(16→1) → sigmoid. Karar sınırını doğrusal olmayan şekilde öğrenebilir; örneğin "URL emin değilse görüntüye bak" gibi bir kuralı. val_B üzerinde BCE kaybıyla eğitilir; val_B'nin %10'u iç doğrulama ve early stopping için ayrılır.
4. **LR stacker (val_B):** aynı iki girdiyle lojistik regresyon. Öğrenilen katsayılar: **görüntü 0.63, URL 0.92.**
5. Her füzyon yöntemi için τ\* ve τ_fpr val_A'da seçilir. Test yalnızca son ölçüm için kullanılır.

Stacker'ların val_B'de eğitilmesinin nedeni şu: val_A zaten T ve w seçiminde kullanıldı. Aynı küme stacker eğitimi için de kullanılırsa sonuçlar iyimser olurdu.

## 8. Weighted soft voting ağırlıkları

val_A'da w (görüntünün ağırlığı) ile PR-AUC ilişkisi:

| w (görüntü) | 1 − w (URL) | val_A PR-AUC |
|---|---|---|
| **0.0** | **1.0** | **0.9972** ← seçilen (w\* = 0) |
| 0.1 | 0.9 | 0.9952 |
| 0.2 | 0.8 | 0.9940 |
| 0.3 | 0.7 | 0.9931 |
| 0.4 | 0.6 | 0.9924 |
| 0.5 | 0.5 | 0.9916 |
| 0.6 | 0.4 | 0.9889 |
| 0.7 | 0.3 | 0.9801 |
| 0.8 | 0.2 | 0.9666 |
| 0.9 | 0.1 | 0.9479 |
| 1.0 | 0.0 | 0.9229 (yalnızca CNN3) |

Eğri w = 0'dan itibaren **sürekli düşüyor**. Görüntüye verilen her pozitif ağırlık sonucu kötüleştiriyor, bu yüzden w\* = 0 seçildi. Soft voting'in test sonucu da BERT-Tiny ile birebir aynı: F1 0.9770, PR-AUC 0.9976.

### "Görüntünün hiç alınmaması bir sorun değil mi?"

**Bir hata değil; RQ2'nin cevabı olan bir bulgu.** Raporda da böyle sunuluyor.

- **Kod doğru çalışıyor.** w ızgarası 0'dan 1'e tarandı ve eğri tekdüze düşüyor. w\* = 0 bir varsayılan değer değil, ölçülmüş en iyi değer. w\* = 0 çıkarsa bunu bildirmek tasarımın parçası; kod bu durumu "görüntü katkısı yok" diye yazdırıyor.
- **Neden böyle?** QR kod, URL'nin deterministik bir kodlamasıdır. Görüntüde URL'nin içermediği yeni bir bilgi yok. Olası tek ek sinyal, verinin nasıl üretildiğinden gelen izler (QR versiyonu, şema bitleri); URL modeli bunları zaten metinden görüyor. Ayrıca görüntü modeli çok daha zayıf (PR-AUC 0.92'ye karşı 0.997). Zayıf ve ilişkili bir modelin olasılığını ortalamaya katmak sıralamayı bozar.
- **Görüntü füzyondan tamamen dışlanmadı.** Stacker'lar görüntüyü kullanıyor (LR katsayısı 0.63). MLP F1'i +0.0016, LR stacker +0.0012 artırıyor ve bootstrap güven aralıkları sıfırı içermiyor. Ama PR-AUC anlamlı biçimde düşüyor (−0.0004 ve −0.0017). Yani kazanç sıralama kalitesinden değil, karar eşiğinin kaymasından geliyor. MLP'nin FPR'si %2.2'ye düşüyor, BERT'te %3.7.
- **Ne zaman sorun olurdu?** Yalnızca proje "çok modlu sistem tek modelden daha iyi olmalı" diye önceden kabul etseydi. Bizim sorumuz "görüntü URL'nin ötesinde bilgi ekliyor mu?" idi ve dürüst cevabı "hayır, anlamlı ölçüde eklemiyor". Bu, rastgele bölme ile ortaya çıkmayacak bir sonuçtu; grup bölme ve bootstrap sayesinde görüldü.
- **Pratik yorum:** Gerçek bir sistemde görüntü modeli asıl karar verici olarak değil, **QR çözülemediğinde yedek** olarak düşünülmeli. E5'te QR okuma oranı her bozulmada %95'in üzerinde kaldı, bu yüzden bu yedeğe nadiren ihtiyaç duyulur.

## 9. Calibrated outputs (kalibre çıktılar) ne demek?

Bir model 0.9 olasılık verdiğinde, gerçekten bu tür örneklerin yaklaşık %90'ı zararlıysa model **kalibre**dir. Füzyonda iki modelin olasılıkları toplandığı için ikisinin de aynı "dili" konuşması gerekir. Biri hep aşırı emin, diğeri çekingen olursa ortalamada aşırı emin olan baskın çıkar.

**Temperature scaling:** Her modelin logit'i tek bir sayıya bölünür: p = sigmoid(z / T). T, val_A'da log-loss en küçük olacak şekilde seçilir.

- **T > 1** → model aşırı emin; olasılıklar 0.5'e doğru yumuşatılır.
- **T < 1** → model çekingen; olasılıklar 0 ve 1'e doğru keskinleştirilir.
- T sıralamayı değiştirmez: PR-AUC ve ROC-AUC aynı kalır, değişen yalnızca olasılıkların ölçeğidir.

| Model | T | ECE önce | ECE sonra | Yorum |
|---|---|---|---|---|
| CNN3 (görüntü) | **1.081** | 0.0165 | 0.0147 | Biraz aşırı emin; hafif yumuşatıldı. Zaten iyi kalibre. |
| BERT-Tiny (URL) | **0.853** | 0.0219 | **0.0075** | Çekingen: label smoothing (0.05) olasılıkları 0 ve 1'den uzak tutuyor. Keskinleştirildi; hata yaklaşık üçte bire indi. |

**ECE (Expected Calibration Error):** Tahminler 15 olasılık kutusuna ayrılır. Her kutuda "ortalama tahmin" ile "gerçek zararlı oranı" arasındaki fark alınır ve örnek sayısına göre ağırlıklı ortalaması hesaplanır. 0 mükemmel kalibrasyondur; 0.01 civarı çok iyidir.

Kalibrasyonun füzyonda etkisi: soft voting olasılıkları doğrudan topladığı için ölçekleri eşit olmalı. Stacker'lar ise kalibre logit'leri girdi olarak alır. Böylece öğrendikleri katsayılar (0.63 / 0.92) iki modelin karşılaştırılabilir ölçekteki güvenini yansıtır.

## 10. Eşikler (seed 42, val_A'da seçildi)

| Model | τ\* (max-F1) | τ_fpr (FPR ≤ %1) |
|---|---|---|
| CNN3 | 0.414 | 0.932 |
| MobileNetV3-Small | 0.536 | 0.914 |
| EfficientNet-B0 | 0.542 | 0.937 |
| TF-IDF + LR | 0.520 | 0.830 |
| BERT-Tiny | 0.653 | 0.951 |
| Soft voting | 0.677 | 0.970 |
| MLP stacker | 0.369 | 0.895 |
| LR stacker | 0.630 | 0.950 |

## 11. Değerlendirme ve kontrol ayarları

| Ayar | Değer |
|---|---|
| Metrikler | Accuracy, Precision, Recall, F1, macro-F1, FPR, PR-AUC, ROC-AUC, Recall@FPR = %1, ECE |
| Bootstrap | B = 1,000, örnekleme birimi = alan adı (eTLD+1), %95 güven aralığı |
| Dejenere eşik | Model tek sınıf tahmin ediyorsa eşiğe bağlı metrikler N/A yazılır |
| Kontroller | K1 yalnızca QR versiyonu · K2 yalnızca URL uzunluğu · K3 şemasız URL ile BERT-Tiny · K4 QR versiyonu kovalarına göre sonuç · K3-img şema var/yok ayrımında görüntü modelleri |
| E5 bozulmaları | 20,000 test görüntüsü; blur σ ∈ {0.5, 1, 1.5, 2, 3}; küçültme ∈ {0.75, 0.5, 0.35, 0.25}; gürültü σ ∈ {0.05, 0.1, 0.2}. JPEG sıkıştırma (kalite 75/50/25) kodda var ama isteğe bağlı (`--jpeg`); bu koşuda çalıştırılmadı. |
