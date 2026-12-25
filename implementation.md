# implementation.md — QR + URL Çok Modlu Quishing Tespiti (CIC-Trap4Phish 2025)

> **Proje:** QR Kod Tabanlı Kimlik Avı Saldırılarının Tespitinde Görüntü ve URL Tabanlı Çok Modlu Yapay Zekâ Yaklaşımının İncelenmesi (TÜBİTAK 2209-A, SBTÜ — Danışman: Halit Bakır)
> **Kaynaklar:** (1) Nejati vd., arXiv:2602.09015v3 — "makale"; (2) yazarın e-postası (Computer Networks sürümü, Bölüm 5.3.6, Tablo 20–21) — "yazar"; (3) `DATASET_REPORT.md` — "rapor"; (4) TÜBİTAK 2209-A önerisi — "öneri".
> **Kural:** Her parametrenin yanında kaynağı yazar. Kaynağı **[biz]** olanlar bizim seçimimizdir; makalede/yazarda karşılığı yoktur ve raporda öyle belirtilmelidir.

---

## 0. Özet: Kararlar tek bakışta

| Konu | Karar | Kaynak |
|---|---|---|
| Ana veri birimi | Tekilleştirilmiş (dedup) URL başına **1 QR–URL çifti** | yazar + öneri |
| Görüntü girdisi | **224×224, gri tonlama (1 kanal)** | yazar |
| Görüntü taban modeli | **3 bloklu hafif CNN (32/64/128 filtre)** — makaleyi yeniden üretme (reproduction) | yazar |
| Görüntü ana modelleri | MobileNetV3-Small, EfficientNet-B0 (ImageNet ağırlıklı), DenseNet121 opsiyonel | öneri |
| URL modelleri | BERT-Tiny + TF-IDF(char n-gram)+LR (ana); DeBERTa-v3-small, ModernBERT-base (opsiyonel) | öneri + yazar |
| URL ince ayar | **lr = 5e-5, batch = 32, epoch = 5** (tüm Transformer'lar için aynı) | yazar |
| Füzyon | Weighted Soft Voting (w ızgara araması) + MLP Late Fusion (stacking) | öneri |
| Bölme | **%70 / %20 / %10**, eTLD+1 grup bazlı, sınıf-tabakalı; val = val_A (%10) + val_B (%10) | öneri |
| Dedup | Bölmeden **önce** normalize URL üzerinden | yazar |
| Ablasyon | Yalnız görüntü / yalnız URL / birleşik (+ kısayol kontrol modelleri) | yazar |
| Metrikler | Accuracy, Precision, Recall, F1, PR-AUC, FPR (pozitif sınıf = malicious) **+ macro P/R/F1** (makale ile kıyas) | öneri + makale |
| İstatistik | Alan adı düzeyinde bootstrap, 1000 tekrar, %95 GA | öneri |
| Feature selection | Derin modellerde **yok** (makale QR/URL için de kullanmadı); SHAP + RF importance yalnızca **açıklanabilirlik/hata analizi** amaçlı el yapımı leksikal özniteliklerde | makale |

---

## 1. Makaleden çıkarılanlar (ne yapmışlar?)

### 1.1 QR/URL kısmı
- **Veri:** ~1M URL'den Python ile QR üretilmiş (430k benign / 575k malicious, Tablo II). Benign kaynaklar: Chakraborty, PhiUSIIL; malicious: Nazario, Chakraborty, Phishing Pot, PhiUSIIL, Cambridge Cybercrime Centre + **çalışma için üretilmiş adversarial set**.
- **Görüntü modeli:** "basic CNN", öznitelik çıkarımı yok. Sonuç (Tablo XII, macro): P = 0.9301, R = 0.8401, **F1 = 0.8828**, eğitim 61,485 s, veri 1,000,000.
- **URL modelleri** (Tablo XII, macro F1): BERT-Tiny **0.9858** (eğitim 1,693 s), DeBERTa-v3 **0.9920**, ModernBERT **0.9930**, DeepSeek-R1-Distill-Qwen 0.9609. URL veri boyutu **1,072,659** (bizim 1,000,000'luk CSV'den farklı → birebir kıyas yapılamaz, raporda not edilmeli).
- **Ayrılabilirlik analizi:** QR görüntüleri için silhouette = 0.002, merkez/sınıf-içi oran = 0.067, benign–malicious SSIM ≈ 0.34–0.35 → görsel olarak neredeyse ayırt edilemez.
- **URL istatistikleri (Cohen's d, malicious lehine):** rakam oranı +0.68, sembol oranı +0.80, IPv4 benzeri desen +0.57, HTTPS ile başlama +0.60, daha uzun query/path.

### 1.2 Feature selection ve ağırlıklar — makalede gerçekte ne var?
- **Feature selection (SHAP + Random Forest importance, top-10/13)** yalnızca **Word, Excel, PDF, HTML** için uygulanmış; sınıflandırıcılar DT/RF/XGBoost, %70/%30 bölme. **QR ve URL için feature selection yapılmamıştır** — CNN ve Transformer'lar uçtan uca öğrenir.
- **Sınıf ağırlığı (class weight):** Makalede **raporlanmamış**.
- **Önceden eğitilmiş ağırlıklar:** Yazar BERT-Tiny, DeBERTa-v3, ModernBERT'in herkese açık ön-eğitimli checkpoint'lerinin ince ayarlandığını belirtiyor. CNN sıfırdan eğitilmiş (3 blok, ön-eğitim yok).
- **Bölme/seed/optimizer/erken durdurma:** arXiv v3'te QR/URL için verilmemiş. Yazarın belirttiği tam konfigürasyon (Bölüm 5.3.6, Tablo 20–21) dergi sürümünde; yayımlandığında aşağıdaki **[biz]** değerleri onunla karşılaştırılıp güncellenmeli.

### 1.3 Yazarın uyarısı ve bunun tasarıma etkisi
> "İyi huylu ve kötü amaçlı QR görüntüleri görsel olarak neredeyse ayırt edilemezdi; sinyalin neredeyse tamamı URL'den geliyordu."

Bu, önerinin araştırma sorusunu ("görüntü URL'ye **ek** katkı sağlıyor mu?") doğrudan destekler. Beklenen sonuç: Füzyon ≈ yalnız-URL. **Bu "başarısızlık" değil, bulgudur** (öneri, Risk 4). Ancak CNN'in %88 F1'i nereden geliyor? Muhtemel cevap: **QR versiyonu / modül yoğunluğu = URL uzunluğu** (bkz. §4.4). Bu yüzden kısayol kontrol modelleri eklenmiştir.

---

## 2. Elimizdeki veri (rapordan) ve tespit edilen sorunlar

| Bileşen | Kayıt | Benign | Malicious |
|---|---|---|---|
| Ana URL CSV (`url_benign_malicious_file.csv`) | 1,000,000 (999,996 tekil) | 429,964 | 570,036 |
| QR CSV + PNG | 1,005,738 | 429,976 | 575,762 |
| OpenCV ile decode = URL | **945,983** | 415,206 | 530,777 |
| Decode edilemeyen | 59,694 | 14,730 (%3.43) | 44,964 (%7.81) |
| Uyumsuz (yalnızca encoding/CRLF) | 61 | 40 | 21 |
| Ana CSV'de olmayan (şemasız alan adı) | 5,721 | 0 | 5,721 |

### 2.1 Düzeltilmesi / dikkat edilmesi gerekenler
1. **Dosya adı çakışması:** Malicious `qr_path` değerleri de `benign_XXXXXX.png` biçiminde. Anahtar asla yalnızca dosya adı olmamalı → **`sample_id = f"{label}_{index}"`** (ör. `mal_000123`).
2. **Rapordaki PNG sayısı:** "Benign ZIP içi PNG = 1,005,738" büyük olasılıkla toplam sayının yanlışlıkla yazılmasıdır (benign CSV = 429,976). `zipfile.namelist()` ile tekrar sayılıp rapor düzeltilmeli.
3. **Decode edilemeyenlerde seçim yanlılığı:** Decode edilemeyenler uzun URL'ler (QR V30–40) ve malicious'ta 2.3 kat daha sık. Bunları atmak, test kümesini sistematik olarak **kısa URL'lere** kaydırır. Çözüm (sırayla):
   - (a) `cv2.wechat_qrcode` veya `zxing-cpp` ile ikinci geçiş decode;
   - (b) hâlâ okunamayanlar: CSV index eşlemesi ile "**mapping-verified**" olarak işaretle (decode doğrulaması yok).
   - Ana deneyler **decode-verified** çiftlerde (öneriyle uyumlu); ek tabloda **decode-verified + mapping-verified** sonuçları raporlanır. Kayıt sayıları her zaman iki versiyon için verilir.
4. **Encoding farkları (61 kayıt):** URL metni için **QR'dan decode edilen UTF-8 metin esas alınır** (CSV mojibake içeriyor). Sondaki `\n`/`\r\n` kırpılır.
5. **Şema (`http://`) kısayolu:** 5,721 malicious kaydın şeması yok; benign kayıtların hepsinde var mı kontrol et. Şemanın varlığı tek başına sınıfı ele veriyorsa, **şema-normalize** varyant (bkz. §4.4, K3) raporlanmalı. Düzeltme kodu: §13.3 (`ensure_scheme`, `strip_scheme`).
6. **Etiket çakışması:** Normalize edildikten sonra aynı URL hem benign hem malicious ise → kayıt **çıkarılır** ve sayısı raporlanır.
7. **COL1–COL545:** Ham URL'nin özel karakterlere göre bölünmüş hâli; Transformer tokenizer'ları ve char n-gram TF-IDF bunu zaten kapsar. **Model girdisi olarak kullanılmaz** (bilgi tekrarı, 545 seyrek sütun). Yalnızca word-level TF-IDF varyantı için istenirse kullanılabilir.

---

## 3. Veri hazırlama hattı (İP1–İP2)

### 3.1 Adımlar
(Kodun kendisi §13'te; çalıştırma sırası §15.2'de.)
```
00_audit.py        Ham veri denetimi: şema, encoding, kopya, çakışma, PNG sayısı (§13.2)
01_index.py        QR CSV'leri oku → sample_id, label, url_csv, qr_zip_path
02_decode.py       OpenCV → WeChat/zxing-cpp ikinci geçiş → url_decoded, decode_status, qr_version, img_w, img_h
03_normalize.py    url_text = url_decoded (yoksa url_csv); strip; url_norm üret
04_dedup.py        url_norm bazında tekilleştir; etiket çakışmalarını at
05_domain.py       eTLD+1 çıkar (tldextract, offline suffix list)
06_split.py        StratifiedGroupKFold(n_splits=10, group=etld1, y=label)
07_cache_images.py 224x224 gri uint8 → numpy memmap
```

### 3.2 URL normalizasyonu (yalnızca dedup + gruplama için; model ham `url_text` görür)
- Baş/son boşluk, `\r`, `\n` kırp
- Şema ve host küçük harf; `www.` kaldırılmaz (anlamlı olabilir)
- Sondaki tek `/` kaldırılır; fragment (`#...`) kaldırılır
- Şemasız ise dedup anahtarı için `http://` varsayılır (model girdisi değişmez)

### 3.3 Dedup politikası (yazarın önerisi)
- Bölmeden **önce**. Aynı `url_norm` + aynı etiket → **ilk kayıt tutulur** (tek QR görseli).
- Raporlanacak: dedup öncesi/sonrası sayılar, silinen kopya sayısı, etiket çakışması sayısı.

### 3.4 Alan adı (eTLD+1) çıkarımı
```python
import tldextract
ext = tldextract.TLDExtract(suffix_list_urls=())   # ağ erişimi olmadan, paketle gelen liste
def etld1(u):
    r = ext(u)
    if r.domain and r.suffix: return f"{r.domain}.{r.suffix}".lower()
    return (r.domain or r.ipv4 or u).lower()            # IP adresi / bozuk URL → kendi grubu
```
- IP adresleri kendi grubunu oluşturur.
- **Dev gruplar:** En büyük 20 eTLD+1'i ve paylarını raporla. Tek bir alan adı bir kümenin >%5'ini oluşturuyorsa bu bir sınırlılık olarak not edilir.
- Paylaşılan barındırma alan adları (ör. `*.github.io`, `*.blogspot.com`, `servebeer.com` gibi dinamik DNS) eTLD+1'de tek grupta toplanır; Public Suffix List bunların bir kısmını (private section) zaten ayırır — `include_psl_private_domains=True` kullan.

### 3.5 Bölme: %70 / %20 / %10 (öneri ile birebir)
```python
from sklearn.model_selection import StratifiedGroupKFold
sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
folds = [te for _, te in sgkf.split(X, y, groups=etld1)]
test  = folds[0]                 # %10
val_A = folds[1]                 # %10 → model seçimi, erken durdurma, eşik, soft-voting w, kalibrasyon
val_B = folds[2]                 # %10 → yalnızca MLP füzyonun eğitimi
train = folds[3:]                # %70
```
- 10 katın 1/2/7'ye dağıtılması oranları birebir verir ve val_A/val_B'nin alan adı bazında ayrık olmasını otomatik garanti eder.
- **Doğrulama testleri (İP2 başarı ölçütü):** küme çiftleri arasında `etld1` kesişimi = ∅; `url_norm` kesişimi = ∅; her kümede sınıf oranı ±1 puan.
- **E4 için ek bölme:** Aynı oranlarla `StratifiedShuffleSplit` (rastgele tabakalı, grup yok), seed 42. Bu bölmede alan adı sızıntı oranı (test alan adlarının yüzde kaçı train'de var) raporlanır.
- Bölme indeksleri `splits/{group,random}_seed42.parquet` olarak dondurulur; **tüm modeller aynı dosyayı okur.**

### 3.6 Görüntü önbelleği
- PNG → gri (`L`) → **224×224**, `Image.resize(..., Image.NEAREST)` değil **`Image.AREA`/`cv2.INTER_AREA`** (QR modüllerinde aliasing'i azaltır) **[biz]**
- Depolama: ~946k × 50,176 B ≈ **47.5 GB** uint8 memmap (`images_224_gray.u8`, sıra = `sample_id` tablosu). Diskte yer: lab PC 954 GB / 4 TB harici HDD yeterli.
- Normalizasyon: CNN için `x/255`, ardından eğitim kümesi ortalama/std'si ile standartlaştırma; ImageNet modelleri için 1 kanal → 3 kanala kopyalanıp ImageNet mean/std.
- **Uyarı:** V40 QR = 177×177 modül; 224 px'te ~1.27 px/modül → yüksek versiyonlu kodlarda modül deseni büyük ölçüde kaybolur. Bu, yazarın konfigürasyonuna sadakat için kabul edilir, sınırlılık olarak yazılır. Ek deney (opsiyonel): 384×384.

---

## 4. Modeller ve hiperparametreler

### 4.1 Görüntü modelleri (E1)

**G0 — Yazarın CNN'i (reproduction baseline)**

| Parametre | Değer | Kaynak |
|---|---|---|
| Girdi | 1×224×224 gri | yazar |
| Mimari | 3 × [Conv3×3 → BN → ReLU → MaxPool2×2], filtre **32 / 64 / 128** | yazar (BN [biz]) |
| Baş | GlobalAvgPool → Dropout(0.5) → Linear(128→1) | [biz] |
| Kayıp | BCEWithLogits | [biz] |
| Optimizer | Adam, lr 1e-3, weight decay 0 | [biz] |
| Batch / epoch | 64 / en fazla 15, early stopping (val_A PR-AUC, patience 3) | [biz] |
| Ön-eğitim | Yok (sıfırdan) | yazar |

**G1 — MobileNetV3-Small, G2 — EfficientNet-B0, (G3 — DenseNet121 opsiyonel)**

| Parametre | Değer | Kaynak |
|---|---|---|
| Ağırlık | torchvision `IMAGENET1K_V1` | öneri / [biz] |
| Girdi | 224×224, gri → 3 kanal kopya | yazar + [biz] |
| Optimizer | AdamW, lr 3e-4 (tüm ağ), wd 1e-4, cosine decay, 1 epoch warmup | [biz] |
| Batch | 64 (G1), 64 (G2, AMP ile 12 GB'a sığar), 32 (G3) | [biz] |
| Epoch | en fazla 10, early stopping (val_A PR-AUC, patience 3) | [biz] |
| Karışık hassasiyet | AMP (fp16) | [biz] |
| Augmentation (ana deney) | **Yok** — yazarla karşılaştırılabilirlik ve E5'in "temiz eğitim → bozulmuş test" tasarımı için | [biz] |

### 4.2 URL modelleri (E2)

**U0 — TF-IDF + Logistic Regression** (klasik taban, öneri)

| Parametre | Değer |
|---|---|
| Vectorizer | `TfidfVectorizer(analyzer="char", ngram_range=(3,5), min_df=3, max_features=500_000, sublinear_tf=True, lowercase=False)` |
| Sınıflandırıcı | `LogisticRegression(solver="saga", max_iter=2000)` |
| Ayar | C ∈ {0.1, 1, 10}, val_A PR-AUC ile seçilir |
| Not | Vectorizer **yalnızca train** üzerinde fit edilir |

Kaynak: öneri (model seçimi), parametreler [biz].

**U1 — BERT-Tiny (ana), U2 — DeBERTa-v3-small, U3 — ModernBERT-base (opsiyonel)**

| Parametre | Değer | Kaynak |
|---|---|---|
| Checkpoint | `prajjwal1/bert-tiny`, `microsoft/deberta-v3-small`, `answerdotai/ModernBERT-base` | yazar (model aileleri) + öneri (DeBERTa **small**) |
| **Learning rate** | **5e-5** | **yazar** |
| **Batch size** | **32** | **yazar** |
| **Epoch** | **5** | **yazar** |
| Optimizer / scheduler | AdamW, wd 0.01, lineer azalma, %6 warmup | [biz] (HF Trainer varsayılanına yakın) |
| max_length | **128** token (önce train'de token uzunluğu p99 ölçülür; p99 > 128 ise 256) | [biz] — ort. URL 46 karakter (rapor) |
| Kesme | Sağdan kesme (URL başı/host korunur) | [biz] |
| Girdi metni | Ham `url_text` (normalize edilmemiş) | [biz] |
| Checkpoint seçimi | 5 epoch içinde en iyi val_A PR-AUC | [biz] |
| Hassasiyet | BERT-Tiny/ModernBERT: fp16; **DeBERTa-v3: bf16** (fp16'da kararsızlık bilinen sorun; RTX 3060 bf16 destekler) | [biz] |

> DeBERTa-v3'ün makaledeki boyutu belirtilmemiş; öneri "small" diyor. Makaleyle sayısal kıyasta bu fark not edilmeli.

### 4.3 Sınıf ağırlıkları
- Dengesizlik hafiftir (~%44 benign / %56 malicious). Makale class weight raporlamıyor.
- **Ana deney: ağırlıksız kayıp** (makaleyle tutarlı) + PR-AUC/FPR odaklı raporlama + val_A'da eşik ayarı.
- **Duyarlılık analizi (opsiyonel):** `w_c = N / (2·N_c)` train kümesi üzerinden. Dedup öncesi 945,983 çift için yaklaşık **w_benign ≈ 1.14, w_malicious ≈ 0.89**; nihai değerler train kümesinden yeniden hesaplanır.
- Hangi seçenek kullanılırsa kullanılsın **tüm modellerde aynı** olmalı.

### 4.4 Kısayol (shortcut) kontrol modelleri — yazarın ablasyon önerisinin uzantısı
Görüntü modelinin URL'den bağımsız bir "görsel" bilgi mi, yoksa yalnızca URL uzunluğunu mu (QR yoğunluğu üzerinden) öğrendiğini ayırmak için:

| Kod | Girdi | Model | Soru |
|---|---|---|---|
| K1 | Yalnızca `qr_version` (veya görüntüdeki modül sayısı) | Lojistik regresyon (one-hot) | QR versiyonu tek başına ne kadar ayırt ediyor? |
| K2 | `len(url_text)` | Lojistik regresyon / küçük GBM | URL uzunluğu tek başına? |
| K3 | URL'den şema (`http(s)://`) çıkarılmış | U1 aynen | Şema var/yok bir veri seti artefaktı mı? |
| K4 | Görüntü modeli, **QR versiyonuna göre tabakalı** test raporu | G0–G2 | Versiyon sabitken CNN hâlâ ayırt edebiliyor mu? |

K1/K2 sonucu CNN'e yakınsa (ör. F1 ≳ 0.85), CNN'in performansı "görsel bilgi" değil "URL uzunluğu vekili" olarak yorumlanmalıdır. Bu, araştırma sorusunun en güçlü kanıtıdır.

---

## 5. Çok modlu füzyon (E3, E6)

### 5.1 Ön adım: kalibrasyon
Farklı modellerin olasılıkları farklı ölçeklerdedir (Transformer'lar aşırı güvenli olma eğiliminde). Her temel model için **val_A üzerinde temperature scaling** (tek parametre T, NLL minimizasyonu) **[biz]**. Füzyon kalibre edilmiş olasılıklarla yapılır; ECE (15 bin) raporlanır.

### 5.2 Weighted Soft Voting
```
p_fused = w · p_img + (1 − w) · p_url
w ∈ {0.00, 0.05, …, 1.00}   (21 değer)
```
- w, **val_A'da PR-AUC** maksimize edilerek seçilir (eşitlikte küçük w tercih edilir). Karar eşiği τ da val_A'da F1-maksimum olarak seçilir; ayrıca τ = 0.5 sonuçları verilir.
- Raporlanacak: seçilen w, val_A üzerinde **w – PR-AUC eğrisi** (E6'nın ana grafiği). Beklenen: w* ≈ 0 → görüntünün katkısı yok.

### 5.3 MLP Late Fusion (stacking)
| Parametre | Değer | Kaynak |
|---|---|---|
| Girdi | `[logit(p_img), logit(p_url)]` (kalibre edilmiş) | öneri + [biz] |
| Mimari | 2 → 16 → ReLU → Dropout(0.1) → 1 | [biz] |
| Eğitim verisi | **val_B** üzerindeki temel model tahminleri (train'de eğitilmiş modellerden) | öneri |
| Optimizer | Adam lr 1e-3, wd 1e-4, batch 256, 50 epoch, val_B içinde %10 iç-doğrulama ile early stopping | [biz] |
| Kontrol | Aynı girdiyle **Lojistik Regresyon stacker** — MLP'nin gereksiz karmaşıklık olup olmadığını gösterir | [biz] |

> MLP val_A'yı görmez; val_A yalnızca temel modeller + soft voting için kullanılır. Test hiçbir aşamada kullanılmaz (öneri §4).

### 5.4 Füzyonda eksik modalite
Gerçek kullanımda QR decode edilemezse URL modeli çalışamaz. Bu durumda: **yalnız-görüntü** tahmini kullanılır ve sonuç "düşük güven" olarak işaretlenir. E5'te bu senaryo ayrıca raporlanır (görüntü dalının pratikte tek gerçek katkısı burada ortaya çıkabilir).

### 5.5 Füzyon kombinasyonları
Ana: **en iyi görüntü modeli × BERT-Tiny** ve **en iyi görüntü modeli × TF-IDF+LR**. Opsiyonel: tüm (G × U) kombinasyonları tablo olarak.

---

## 6. Deneyler

Tüm karşılaştırmalar **aynı test kümesi (group split, decode-verified çiftler)** üzerindedir.

| Deney | İçerik | Çıktı |
|---|---|---|
| **E1** | G0, G1, G2, (G3) — yalnız görüntü | Metrik tablosu + eğitim süresi + K4 (versiyona göre) |
| **E2** | U0, U1, (U2, U3) — yalnız URL | Metrik tablosu + eğitim/çıkarım süresi |
| **E3** | Füzyon (soft voting, MLP, LR-stacker) vs. tekil modeller | **Ablasyon tablosu: yalnız-görüntü / yalnız-URL / birleşik** + bootstrap ΔF1, ΔPR-AUC |
| **E4** | Rastgele tabakalı vs. eTLD+1 grup bölme (G-en iyi, U0, U1, füzyon) | Δ performans; alan adı sızıntı oranı |
| **E5** | Bozulmalar (aşağıda), temiz eğitim → bozulmuş test | Decode başarısı + sınıflandırma metrikleri vs. şiddet eğrileri |
| **E6** | w taraması + soft voting vs. MLP vs. LR-stacker | w–PR-AUC eğrisi, yöntem kıyası |
| **K1–K4** | Kısayol kontrolleri (§4.4) | Tek tablo |

### 6.1 E5 bozulma ızgarası **[biz]**
Bozulma **orijinal çözünürlükte** uygulanır → (a) decode denemesi (OpenCV + WeChat), (b) 224×224'e indirgenip görüntü modeline verilir, (c) decode başarılıysa URL modeli + füzyon, değilse yalnız-görüntü.

| Bozulma | Şiddet seviyeleri |
|---|---|
| Gaussian blur (σ, px) | 0.5, 1.0, 1.5, 2.0, 3.0 |
| Çözünürlük düşürme (ölçek, sonra geri büyütme) | 0.75, 0.50, 0.35, 0.25 |
| Gaussian gürültü (σ, [0,1] ölçeğinde) | 0.05, 0.10, 0.20 |
| JPEG sıkıştırma (kalite) — opsiyonel | 75, 50, 25 |

- Bozulmalar sabit seed ile (42) **bir kez** üretilip kaydedilir; tüm modeller aynı bozulmuş görüntüleri görür.
- Test kümesinin tamamı yerine sınıf-tabakalı **20,000 örneklik** alt küme yeterlidir (hesaplama bütçesi).
- Raporlanacak üç eğri: decode oranı, yalnız-görüntü F1, sistem F1 (decode + füzyon/geri düşüş).

---

## 7. Değerlendirme

### 7.1 Metrikler
- Pozitif sınıf = **malicious (1)**. Accuracy, Precision, Recall, F1, **PR-AUC (average precision)**, **FPR**, ROC-AUC — öneri.
- **Macro** Precision/Recall/F1 — yalnızca makale Tablo XII ile kıyas için.
- İki eşik: τ = 0.5 (öneri) ve val_A'da seçilen τ*.
- Ek: belirli bir FPR'de (%1) Recall — güvenlik uygulamaları için anlamlı **[biz]**.

### 7.2 İstatistiksel test
- **Alan adı düzeyinde (cluster) bootstrap:** test kümesindeki eTLD+1 grupları yerine koyarak örneklenir, **B = 1000**, seed 42. Her tekrarda tekil ve füzyon modellerinin F1 ve PR-AUC'si aynı örneklemde hesaplanır → **Δ = füzyon − en iyi tekil**, %95 persentil güven aralığı.
- Yorum: GA 0'ı içeriyorsa "görüntü dalı anlamlı katkı sağlamadı".
- Opsiyonel: eşleşik tahminler için McNemar testi.

### 7.3 Seed ve tekrarlanabilirlik
- Ana seed **42** (bölme, bootstrap, bozulmalar).
- Model eğitiminde mümkünse **3 seed (42, 43, 44)** — ortalama ± std. Hesaplama yetmezse G1, U1 ve füzyon için 3 seed, diğerleri 1 seed.
- `torch.backends.cudnn.deterministic=True`, tüm sürümler `requirements.lock`'ta.

---

## 8. Hesaplama bütçesi (RTX 3060 12 GB, 32 GB RAM)

| İş | Tahmini süre | Not |
|---|---|---|
| Decode 2. geçiş (WeChat/zxing, ~60k görüntü) | < 1 saat | Rapordaki tam tarama 73 dk / 1M |
| Görüntü önbelleği (946k) | 2–4 saat | Bir kez |
| G0 (3-blok CNN), ~660k train | 1–3 saat/epoch | Makale: 61,485 s toplam |
| G1 MobileNetV3-Small | ~1–2 saat/epoch | Veri yükleme memmap'ten |
| G2 EfficientNet-B0 | ~3–5 saat/epoch | Bütçe yetmezse train'i tabakalı %30'a indir (öneri Risk 1–2) |
| U1 BERT-Tiny, 5 epoch | ~30–60 dk | Makale: 1,693 s |
| U2 DeBERTa-v3-small, 5 epoch | ~8–12 saat | Opsiyonel |
| U0 TF-IDF+LR | ~30–60 dk (CPU) | |

**B planı (öneri Risk 1–2):** Train kümesi sınıf ve grup yapısı korunarak alt örneklenir (ör. train'in %30'u); **val/test asla küçültülmez**, böylece tüm sonuçlar aynı test üzerinde kalır.

---

## 9. Web prototipi (İP8)
- Girdi: QR görseli **veya** URL.
- QR akışı: decode (OpenCV → WeChat yedek) → görüntü modeli + URL modeli → füzyon. Decode başarısızsa yalnız-görüntü + "düşük güven" uyarısı.
- URL akışı: yalnız URL modeli.
- Çıktı: risk skoru (kalibre olasılık), etiket, hangi modalitelerin kullanıldığı.
- **Güvenlik:** Sistem URL'yi **asla açmaz/fetch etmez**; "benign" sonucu "güvenli" olarak sunulmaz (öneri §4).
- Teknoloji önerisi **[biz]**: FastAPI + ONNX Runtime (CPU'da çalışan G1 + U1 yeterince hafif).

---

## 10. Klasör yapısı ve konfigürasyon

```
project/
├── requirements.txt             # §14 — ayrı dosya
├── requirements.lock            # kurulumdan sonra: pip freeze > requirements.lock
├── configs/default.yaml
├── scripts/                     # 00_audit … 07_cache_images (§13, §15.2)
├── data/
│   ├── raw/                     # ZIP'ler, ana CSV (salt okunur)
│   ├── interim/index.parquet    # sample_id, label, url_csv, url_decoded, decode_status, qr_version
│   ├── processed/pairs.parquet  # dedup sonrası, url_text, url_norm, etld1
│   ├── cache/images_224_gray.u8
│   └── splits/{group,random}_seed42.parquet
├── src/{data,models,train,fusion,eval,robustness}/
├── outputs/{preds,metrics,figures}/   # her model için test/val_A/val_B olasılıkları (parquet)
└── app/                               # web prototipi
```

Her modelin tahminleri `outputs/preds/{model}_{split}.parquet` (`sample_id, p, logit`) olarak kaydedilir; füzyon ve bootstrap yalnızca bu dosyaları okur → modeller yeniden eğitilmeden tüm analizler tekrarlanabilir.

```yaml
# configs/default.yaml
seed: 42
data:
  pair_set: decode_verified        # decode_verified | decode_or_mapping
  dedup_key: url_norm
  split: {method: stratified_group, group: etld1, n_folds: 10, test: [0], val_A: [1], val_B: [2]}
image:
  size: 224
  channels: 1
  resize_interp: area
models:
  cnn3:       {filters: [32, 64, 128], lr: 1.0e-3, batch: 64, max_epochs: 15, patience: 3}
  mnv3s:      {weights: IMAGENET1K_V1, lr: 3.0e-4, wd: 1.0e-4, batch: 64, max_epochs: 10, patience: 3}
  effb0:      {weights: IMAGENET1K_V1, lr: 3.0e-4, wd: 1.0e-4, batch: 64, max_epochs: 10, patience: 3}
  tfidf_lr:   {ngram: [3, 5], min_df: 3, max_features: 500000, C_grid: [0.1, 1, 10]}
  bert_tiny:  {ckpt: prajjwal1/bert-tiny,         lr: 5.0e-5, batch: 32, epochs: 5, max_len: 128}
  deberta_s:  {ckpt: microsoft/deberta-v3-small,  lr: 5.0e-5, batch: 32, epochs: 5, max_len: 128, bf16: true}
  modernbert: {ckpt: answerdotai/ModernBERT-base, lr: 5.0e-5, batch: 32, epochs: 5, max_len: 128}
loss: {class_weight: none}         # none | balanced (duyarlılık analizi)
fusion:
  calibrate: temperature
  soft_voting: {w_grid_step: 0.05, select_on: val_A, metric: pr_auc}
  mlp: {hidden: 16, dropout: 0.1, lr: 1.0e-3, epochs: 50, train_on: val_B}
eval:
  thresholds: [0.5, tuned_on_val_A]
  bootstrap: {B: 1000, unit: etld1, ci: 0.95}
robustness:
  subset_size: 20000
  blur_sigma: [0.5, 1.0, 1.5, 2.0, 3.0]
  downscale: [0.75, 0.5, 0.35, 0.25]
  noise_sigma: [0.05, 0.1, 0.2]
```

---

## 11. Öneri metni ile tutarlılık kontrolü

| Öneride | Bu planda | Durum |
|---|---|---|
| MobileNetV3-Small, EfficientNet-B0, DenseNet121 (ops.) | G1, G2, G3 | ✅ Korundu; **yazarın 3-blok CNN'i (G0) reproduction baseline olarak eklendi** |
| BERT-Tiny, TF-IDF+LR, DeBERTa-v3-small (ops.) | U1, U0, U2 | ✅ ModernBERT opsiyonel eklendi (yazar) |
| Weighted Soft Voting + MLP | §5.2, §5.3 | ✅ Kalibrasyon ve LR-stacker kontrolü eklendi |
| %70/%20/%10, eTLD+1, val iki alt küme | §3.5 | ✅ Birebir |
| Yalnız doğrulanmış çiftler | §2.1-3 | ✅ + mapping-verified ek tablo (seçim yanlılığı için) |
| E1–E6 | §6 | ✅ + K1–K4 kısayol kontrolleri |
| Acc, P, R, F1, PR-AUC, FPR; domain bootstrap %95 GA | §7 | ✅ + macro metrikler (makale kıyası) |
| Bozulmalar: bulanıklık, çözünürlük, gürültü | §6.1 | ✅ Seviyeler sabitlendi |
| Web arayüzü, URL'yi açmama | §9 | ✅ |

**Öneriye eklenmesi tavsiye edilen tek cümle:** "Görüntü tabanlı modellerin başarımının URL uzunluğu/QR versiyonu gibi kodlama kaynaklı vekil değişkenlerden ne ölçüde kaynaklandığı, yalnızca QR versiyonu ve URL uzunluğu ile eğitilen kontrol modelleriyle ayrıca sınanacaktır."

---

## 12. Açık noktalar
1. Dergi sürümündeki Tablo 20–21 yayımlandığında optimizer, CNN baş katmanı, epoch ve bölme bilgileri **[biz]** değerleriyle karşılaştırılmalı.
2. Makalenin URL veri boyutu (1,072,659) ile bizim CSV'miz (1,000,000) farklı; yazara hangi ek URL'lerin kullanıldığı sorulabilir.
3. QR görüntülerinin orijinal piksel boyutu ve hata düzeltme seviyesi (L/M/Q/H) sınıflar arasında aynı mı? `02_decode.py` bunu ölçmeli; farklıysa ciddi bir görsel kısayoldur.

---

## 13. Veri düzeltme kodu

### 13.1 İlkeler
- **Ham dosyalar asla değiştirilmez.** ZIP'ler ve ana CSV `data/raw/` altında salt okunur durur; her düzeltme kodla yapılır ve **yeni sütun** olarak yazılır. Böylece her adım tekrarlanabilir ve hakeme gösterilebilir.
- Her düzeltme bir **bayrak sütunu** bırakır (`had_scheme`, `mojibake_fixed`, `decode_method` …). Raporlardaki tüm sayılar bu sütunlardan üretilir.
- CSV okurken **`keep_default_na=False`** zorunludur: aksi hâlde `null`, `NA`, `nan` gibi metinler içeren URL'ler pandas tarafından boş değere çevrilir.

| Sorun (§2.1) | Fonksiyon | Üretilen sütun |
|---|---|---|
| Sonda `\n`, `\r\n`, boşluk | `clean_ws` | `url_text` |
| Latin-1 / cp932 mojibake (`PÃ¡draig`, `sociﾃｩtﾃｩ`) | `fix_mojibake` (QR decode metni yoksa) | `url_text`, `mojibake_fixed` |
| Şemasız URL (`unsualactivity.servebeer.com`) | `ensure_scheme` | `url_model`, `had_scheme` |
| Şema kısayolu testi (K3) | `strip_scheme` | `url_noscheme` |
| Kopya / http–https ikizleri | `url_norm` | `url_norm` |
| Alan adı grubu | `etld1` | `etld1` |
| Dosya adı çakışması (`benign_XXXXXX.png` her iki sınıfta) | `sample_id = f"{prefix}_{index}"` | `sample_id` |
| Decode edilemeyen QR'lar | `QRDecoder` (OpenCV → WeChat → zxing-cpp) | `url_decoded`, `decode_method`, `pair_set` |

**Model girdisi kararı:** URL modelleri ana deneyde `url_model` sütununu görür (şemasız olanlara `http://` eklenmiş kanonik biçim; tarayıcının da yaptığı budur). K3 deneyinde `url_noscheme` kullanılır. QR görüntüsü **değiştirilmez**: görüntü orijinal (şemasız) metni kodlamaya devam eder; bu fark sınırlılık olarak raporlanır.

### 13.2 `scripts/00_audit.py` — ham veri denetimi (ilk çalıştırılacak script)
```python
"""Ham veriyi değiştirmeden denetler; sonuçlar outputs/audit.json'a yazılır."""
import argparse, json, zipfile
from collections import Counter
from pathlib import Path, PureWindowsPath
import pandas as pd
from src.data.clean import clean_ws, scheme_of, looks_mojibake, is_ip_host

ZIPS = {"ben": "QR_All_benign.zip", "mal": "QR_All_Malicious.zip"}

def read_qr_csv(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        pngs = [n for n in z.namelist() if n.lower().endswith(".png")]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
    return df, pngs

def url_stats(urls: pd.Series) -> dict:
    u = urls.map(clean_ws)
    sch = u.map(scheme_of)
    lens = u.str.len()
    return {
        "n": int(len(u)),
        "scheme_counts": {k or "<yok>": int(v) for k, v in Counter(sch).items()},
        "ip_host": int(u.map(is_ip_host).sum()),
        "non_ascii": int(u.map(lambda s: not s.isascii()).sum()),
        "mojibake_suspect": int(u.map(looks_mojibake).sum()),
        "had_trailing_ws": int((urls != u).sum()),
        "len_mean": float(lens.mean()), "len_p50": float(lens.median()),
        "len_p99": float(lens.quantile(.99)), "len_max": int(lens.max()),
        "exact_duplicates": int(u.duplicated().sum()),
    }

def main(raw: Path, out: Path):
    report = {}
    qr = {}
    for prefix, zname in ZIPS.items():
        df, pngs = read_qr_csv(raw / zname)
        base = Counter(PureWindowsPath(p).name for p in pngs)
        csv_base = df["qr_path"].map(lambda p: PureWindowsPath(p).name)
        report[f"zip_{prefix}"] = {
            "csv_rows": len(df), "png_files": len(pngs),
            "dup_png_basenames_in_zip": sum(c > 1 for c in base.values()),
            "csv_paths_missing_in_zip": int((~csv_base.isin(base)).sum()),
            "url": url_stats(df["url"]),
        }
        qr[prefix] = df.assign(label=int(prefix == "mal"))
    # sınıflar arası dosya adı çakışması
    b = set(qr["ben"]["qr_path"].map(lambda p: PureWindowsPath(p).name))
    m = set(qr["mal"]["qr_path"].map(lambda p: PureWindowsPath(p).name))
    report["basename_collisions_between_classes"] = len(b & m)
    # sınıflar arası aynı URL (etiket çakışması, ham düzeyde)
    allq = pd.concat(qr.values())
    allq["u"] = allq["url"].map(clean_ws)
    n_lab = allq.groupby("u")["label"].nunique()
    report["cross_label_conflicts_raw"] = int((n_lab > 1).sum())
    # ana CSV ile karşılaştırma
    main_df = pd.read_csv(raw / "url_benign_malicious_file.csv", usecols=["url", "target"],
                          dtype={"url": str}, keep_default_na=False)
    main_df["u"] = main_df["url"].map(clean_ws)
    merged = allq.merge(main_df[["u", "target"]].drop_duplicates("u"), on="u", how="left")
    report["main_csv"] = {
        "url": url_stats(main_df["url"]),
        "qr_rows_not_in_main": int(merged["target"].isna().sum()),
        "label_disagree_with_main": int((merged["target"].notna()
                                         & (merged["target"].astype(float) != merged["label"])).sum()),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("outputs/audit.json"))
    a = ap.parse_args(); main(a.raw, a.out)
```
**Bakılacak çıktılar:** `scheme_counts` iki sınıfta nasıl dağılıyor (şema kısayolu var mı?), `png_files` (rapordaki 1,005,738 sayısı düzeliyor mu?), `basename_collisions_between_classes` (> 0 bekleniyor → `sample_id` şart), `cross_label_conflicts_raw`, `label_disagree_with_main`.

### 13.3 `src/data/clean.py` — URL düzeltme fonksiyonları
```python
import re
from urllib.parse import urlsplit
import tldextract

try:
    import ftfy
except ImportError:          # ftfy yoksa elle düzeltme yine çalışır
    ftfy = None

_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
_NOSLASH = ("mailto:", "tel:", "sms:", "smsto:", "javascript:", "data:", "geo:", "wifi:", "bitcoin:")
_IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_MOJIBAKE_RE = re.compile(r"(Ã.|Â.|â€|ï¿½|ﾃ.)")
_EXT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)  # çevrimdışı

def clean_ws(u) -> str:
    """Satır sonu/sekme karakterlerini siler, baş-son boşluğu kırpar."""
    if u is None:
        return ""
    return re.sub(r"[\r\n\t]", "", str(u)).strip()

def looks_mojibake(u: str) -> bool:
    return bool(_MOJIBAKE_RE.search(u))

def fix_mojibake(u: str) -> str:
    """PÃ¡draig → Pádraig (latin-1), sociﾃｩtﾃｩ → société (cp932). Yalnızca şüpheli metinde çalışır."""
    if not looks_mojibake(u):
        return u
    for enc in ("latin-1", "cp1252", "cp932"):
        try:
            fixed = u.encode(enc).decode("utf-8")
            if not looks_mojibake(fixed):
                return fixed
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return ftfy.fix_text(u) if ftfy else u

def scheme_of(u: str) -> str:
    m = _SCHEME_RE.match(u)
    if m:
        return m.group(1).lower()
    lu = u.lower()
    for s in _NOSLASH:
        if lu.startswith(s):
            return s[:-1]
    return ""

def ensure_scheme(u: str, default: str = "http") -> str:
    """Şemasız URL'ye varsayılan şema ekler: 'abc.com/x' → 'http://abc.com/x'."""
    if scheme_of(u):
        return u
    if u.startswith("//"):
        return f"{default}:{u}"
    return f"{default}://{u}"

def strip_scheme(u: str) -> str:
    """K3 deneyi: 'https://abc.com' → 'abc.com'."""
    return _SCHEME_RE.sub("", u, count=1)

def _host(u: str) -> str:
    try:
        return (urlsplit(ensure_scheme(u)).hostname or "").rstrip(".")
    except ValueError:
        return ""

def is_ip_host(u: str) -> bool:
    h = _host(u)
    return bool(_IPV4_RE.match(h)) or ":" in h      # IPv4 veya IPv6

def url_norm(u: str) -> str:
    """YALNIZCA dedup/gruplama anahtarı — model girdisi değildir.
    Şema atılır (http/https ikizleri birleşir), host küçük harf, varsayılan port,
    sondaki '/' ve fragment kaldırılır."""
    u = ensure_scheme(clean_ws(u))
    try:
        p = urlsplit(u)
    except ValueError:
        return u.lower()
    netloc = p.netloc.lower()
    for dp in (":80", ":443"):
        if netloc.endswith(dp):
            netloc = netloc[: -len(dp)]
    netloc = netloc.rstrip(".")
    key = netloc + p.path.rstrip("/")
    if p.query:
        key += "?" + p.query
    return key

def etld1(u: str) -> str:
    r = _EXT(ensure_scheme(u))
    if r.domain and r.suffix:
        return f"{r.domain}.{r.suffix}".lower()
    return (_host(u) or r.domain or u).lower()     # IP / bozuk URL → kendi grubu
```

### 13.4 `src/data/qr_io.py` — ZIP'ten okuma ve QR çözme
1M PNG'yi diske açmak (özellikle NTFS'te) saatler sürer ve gereksizdir. Görüntüler **doğrudan ZIP'ten** okunur; her işçi süreç kendi `ZipFile` nesnesini açar.
```python
import zipfile
from pathlib import PurePosixPath, PureWindowsPath
import cv2, numpy as np

def member_index(zip_path) -> dict:
    """basename → ZIP içi tam yol. CSV'deki 'Output\\QR_All_benign\\qrs\\benign_000001.png' ile eşlenir."""
    with zipfile.ZipFile(zip_path) as z:
        return {PurePosixPath(n).name: n for n in z.namelist() if n.lower().endswith(".png")}

def csv_basename(qr_path: str) -> str:
    return PureWindowsPath(qr_path).name   # hem '\' hem '/' ayırıcıyla çalışır

class QRDecoder:
    """OpenCV → WeChat → zxing-cpp kademeli çözücü. İlk başarılı sonucu döndürür."""
    def __init__(self):
        self.cv = cv2.QRCodeDetector()
        self.wc = cv2.wechat_qrcode_WeChatQRCode() if hasattr(cv2, "wechat_qrcode_WeChatQRCode") else None
        try:
            import zxingcpp
            self.zx = zxingcpp
        except ImportError:
            self.zx = None

    def decode(self, gray):
        txt, _, _ = self.cv.detectAndDecode(gray)
        if txt:
            return txt, "opencv", None
        if self.wc is not None:
            res, _ = self.wc.detectAndDecode(gray)
            if res and res[0]:
                return res[0], "wechat", None
        if self.zx is not None:
            r = self.zx.read_barcodes(gray, formats=self.zx.BarcodeFormat.QRCode)
            if r:
                return r[0].text, "zxing", getattr(r[0], "version", None)  # alan adı zxing-cpp sürümüne bağlı
        return None, "fail", None

# --- çok süreçli işçi ---
_Z, _DEC = None, None
def init_worker(zip_path):
    global _Z, _DEC
    _Z, _DEC = zipfile.ZipFile(zip_path), QRDecoder()

def decode_one(args):
    sample_id, member = args
    img = cv2.imdecode(np.frombuffer(_Z.read(member), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return sample_id, None, "unreadable", None, 0, 0
    txt, how, ver = _DEC.decode(img)
    return sample_id, txt, how, ver, img.shape[0], img.shape[1]

def load_resized(args, size=224):
    """Önbellek için: ZIP → gri → INTER_AREA ile size×size uint8."""
    i, member = args
    img = cv2.imdecode(np.frombuffer(_Z.read(member), np.uint8), cv2.IMREAD_GRAYSCALE)
    return i, cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
```
Kullanım (`02_decode.py`): `multiprocessing.Pool(processes=os.cpu_count()-1, initializer=init_worker, initargs=(zip_path,))` ile `imap_unordered(decode_one, tasks, chunksize=256)`. Sonuçlar her 50,000 kayıtta bir parquet'e eklenir; script yeniden başlatılırsa tamamlanan `sample_id`'ler atlanır (73 dakikalık işin yarıda kesilmesine karşı).

**WeChat çözücü notu:** Model dosyaları (`detect.prototxt/caffemodel`, `sr.prototxt/caffemodel`) verilmezse klasik dedektörle çalışır. Dosyalar indirilip yapıcıya verilirse yoğun (V30–40) QR'larda başarı belirgin artar.

### 13.5 `src/data/build.py` — sütunları üretme, eşleşme durumu, dedup
```python
import numpy as np, pandas as pd
from .clean import clean_ws, fix_mojibake, looks_mojibake, scheme_of, ensure_scheme, strip_scheme, url_norm, etld1

def match_status(url_csv: str, decoded) -> str:
    if decoded is None or decoded == "":
        return "fail"
    a, d = clean_ws(url_csv), clean_ws(decoded)
    if a == d:
        return "match"
    if fix_mojibake(a) == d:
        return "match_after_fix"      # raporun 61 kaydı buraya düşmeli
    return "mismatch"                 # elle incelenir, decode_verified'a alınmaz

def build_url_columns(df: pd.DataFrame) -> pd.DataFrame:
    """df: sample_id, label, url_csv, url_decoded, decode_method"""
    df = df.copy()
    df["match_status"] = [match_status(a, d) for a, d in zip(df.url_csv, df.url_decoded)]
    ok = df.match_status.isin(["match", "match_after_fix"])
    raw = df.url_csv.map(clean_ws)
    df["mojibake_fixed"] = ~ok & raw.map(looks_mojibake)
    # Metin önceliği: QR'dan doğru çözülen UTF-8 metin > düzeltilmiş CSV metni
    df["url_text"] = np.where(ok, df.url_decoded.fillna("").map(clean_ws), raw.map(fix_mojibake))
    df["had_scheme"] = df.url_text.map(lambda u: scheme_of(u) != "")
    df["url_model"] = df.url_text.map(ensure_scheme)      # ana deney girdisi
    df["url_noscheme"] = df.url_model.map(strip_scheme)   # K3 girdisi
    df["url_norm"] = df.url_text.map(url_norm)
    df["etld1"] = df.url_model.map(etld1)
    df["pair_set"] = np.where(ok, "decode_verified",
                      np.where(df.match_status == "fail", "mapping_verified", "excluded"))
    return df

def dedup(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n0 = len(df)
    n_lab = df.groupby("url_norm")["label"].nunique()
    conflicts = n_lab[n_lab > 1].index
    df = df[~df.url_norm.isin(conflicts) & (df.pair_set != "excluded")]
    rank = df.pair_set.map({"decode_verified": 0, "mapping_verified": 1})
    df = (df.assign(_r=rank).sort_values(["url_norm", "_r", "sample_id"])
            .drop_duplicates("url_norm", keep="first").drop(columns="_r"))
    log = {"before": n0, "label_conflict_keys": len(conflicts), "after": len(df),
           "by_pair_set": df.pair_set.value_counts().to_dict(),
           "by_label": df.label.value_counts().to_dict()}
    return df.reset_index(drop=True), log
```
`dedup` çıktısındaki `log` sözlüğü `outputs/dedup_log.json`'a yazılır; makaledeki ve rapordaki tüm "örnek sayısı" ifadeleri buradan alınır.

### 13.6 `src/data/split.py` — bölme ve sızıntı testi
```python
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

NAMES = {0: "test", 1: "val_A", 2: "val_B"}

def group_split(df, seed=42):
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=np.int8)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(df)), df.label, groups=df.etld1)):
        fold[te] = k
    return pd.Series([NAMES.get(f, "train") for f in fold], index=df.index, name="split")

def random_split(df, seed=42):
    """E4 karşılaştırması: aynı oranlar, grup yok."""
    y, idx = df.label.values, np.arange(len(df))
    s = np.array(["train"] * len(df), dtype=object)
    rest, test = next(StratifiedShuffleSplit(1, test_size=0.10, random_state=seed).split(idx, y))
    s[test] = "test"
    tr, val = next(StratifiedShuffleSplit(1, test_size=0.20 / 0.90, random_state=seed).split(rest, y[rest]))
    va, vb = next(StratifiedShuffleSplit(1, test_size=0.5, random_state=seed).split(rest[val], y[rest[val]]))
    s[rest[val][va]], s[rest[val][vb]] = "val_A", "val_B"
    return pd.Series(s, index=df.index, name="split")

def check_split(df, split, strict_group=True):
    parts = {k: df[split == k] for k in ["train", "val_A", "val_B", "test"]}
    for a in parts:
        for b in parts:
            if a < b:
                assert not set(parts[a].url_norm) & set(parts[b].url_norm), f"URL sızıntısı {a}-{b}"
                if strict_group:
                    assert not set(parts[a].etld1) & set(parts[b].etld1), f"alan adı sızıntısı {a}-{b}"
    test_dom = set(parts["test"].etld1)
    leak = len(test_dom & set(parts["train"].etld1)) / max(len(test_dom), 1)
    print(df.groupby(split)["label"].agg(["size", "mean"]), f"\ntest alan adı train'de de var: %{100*leak:.1f}")
    return leak
```
Grup bölmede `check_split(..., strict_group=True)` hata vermeden geçmeli; rastgele bölmede `strict_group=False` ile çalıştırılır ve sızıntı oranı E4 tablosuna yazılır.

---

## 14. Ortam kurulumu ve `requirements.txt`

Bağımlılıklar projede **ayrı bir dosyada**, `requirements.txt` içinde tutulur (bu md'nin yanında verildi). Kurulumdan sonra tam sürümler `requirements.lock`'a dondurulur; raporda bu dosya referans gösterilir.

### 14.1 Sürümler
| Bileşen | Öneri | Neden |
|---|---|---|
| Python | **3.11** (3.10–3.12 olur) | PyTorch/transformers ile en sorunsuz |
| NVIDIA sürücüsü | Güncel Game Ready/Studio | RTX 3060 → CUDA 12.x |
| PyTorch | ≥ 2.3, **CUDA'lı wheel** | `pip install torch` tek başına Windows'ta CPU sürümü kurabilir |
| transformers | **≥ 4.48** | ModernBERT bu sürümle geldi. **5.x'te `bert-tiny` tokenizer'ı için §16.1'deki `load_tokenizer()` şarttır.** |
| OpenCV | **`opencv-contrib-python`** | `wechat_qrcode` yalnızca contrib'de. `opencv-python` ile **aynı anda kurulmamalı** (çakışır) |
| sentencepiece + protobuf | gerekli | DeBERTa-v3 tokenizer'ı |

### 14.2 Kurulum
```bash
# 1) Sanal ortam
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux/macOS:  source .venv/bin/activate
python -m pip install --upgrade pip

# 2) Önce CUDA'lı PyTorch (güncel komutu pytorch.org "Get Started" sayfasından doğrulayın)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3) Geri kalan her şey
pip install -r requirements.txt

# 4) Sürümleri dondur
pip freeze > requirements.lock
```

### 14.3 Ortam doğrulama (`scripts/check_env.py`)
```python
import torch, cv2, sklearn, transformers, tldextract
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())
print("opencv", cv2.__version__, "| wechat_qrcode:", hasattr(cv2, "wechat_qrcode_WeChatQRCode"))
print("sklearn", sklearn.__version__, "| transformers", transformers.__version__)
try:
    import zxingcpp; print("zxing-cpp OK")
except ImportError:
    print("zxing-cpp YOK")
print(tldextract.TLDExtract(suffix_list_urls=())("http://a.b.example.co.uk/x"))
```
Beklenen: CUDA `True`, GPU `NVIDIA GeForce RTX 3060`, bf16 `True`, wechat_qrcode `True`, son satırda `suffix='co.uk'`.

### 14.4 Önceden indirilecek ağırlıklar
İlk çalıştırmada otomatik inerler; lab bilgisayarında internet kısıtlıysa önceden indirilip `HF_HOME` / `TORCH_HOME` klasörü kopyalanır:
- Hugging Face: `prajjwal1/bert-tiny` (~17 MB), `microsoft/deberta-v3-small` (~550 MB), `answerdotai/ModernBERT-base` (~600 MB)
- torchvision: MobileNetV3-Small, EfficientNet-B0, DenseNet121 ImageNet ağırlıkları (toplam ~50 MB)

---

## 15. Model eğitimi için gerekenler

### 15.1 Donanım ve disk kontrol listesi
| Gereksinim | Değer | Durum |
|---|---|---|
| GPU | RTX 3060 12 GB (lab) | ✅ Tüm modeller için yeterli (EfficientNet-B0 bs 64 AMP ile) |
| RAM | 32 GB (lab) | ✅ Görüntüler RAM'e **yüklenmez**, memmap'ten okunur |
| Disk | ~60 GB boş alan | Ham veri ~1.7 GB + CSV 0.64 GB + görüntü önbelleği **47.5 GB** + checkpoint/tahmin ~5 GB + HF önbelleği ~1.5 GB |
| Kişisel PC (16 GB RAM, 250 GB) | Denetim, decode, dedup, bölme | Görüntü önbelleği ve eğitim **lab PC'de** yapılmalı |
| Yedek | 4 TB harici HDD | `splits/`, `outputs/preds/`, en iyi checkpoint'ler, `requirements.lock`, `configs/` |

### 15.2 Çalıştırma sırası
```bash
python scripts/check_env.py                                   # §14.3
python -m scripts.00_audit   --raw data/raw                   # §13.2 → outputs/audit.json
python -m scripts.01_index   --raw data/raw                   # sample_id, label, url_csv, zip üyesi
python -m scripts.02_decode  --workers 15                     # §13.4 → interim/decode.parquet (devam ettirilebilir)
python -m scripts.03_build                                    # §13.5 build_url_columns + dedup → processed/pairs.parquet
python -m scripts.06_split   --seed 42                        # §13.6 group + random bölme, check_split
python -m scripts.07_cache_images --size 224                  # → cache/images_224_gray.npy (lab PC)

python -m src.train.tfidf_lr   --config configs/default.yaml               # U0
python -m src.train.url        --model bert_tiny  --seed 42                # U1 (+ deberta_s, modernbert)
python -m src.train.image      --model cnn3       --seed 42                # G0 (+ mnv3s, effb0)
python -m src.train.controls                                               # K1–K4
python -m src.fusion.run       --img best --url bert_tiny                  # kalibrasyon, soft voting, MLP, LR-stacker
python -m src.eval.bootstrap   --B 1000                                    # alan adı bootstrap, %95 GA
python -m src.robustness.run   --subset 20000                              # E5
```
Script adları önerilir; önemli olan sıranın ve girdi/çıktı dosyalarının bu şekilde sabit kalmasıdır.

### 15.3 Görüntü önbelleği ve Dataset
```python
# scripts/07_cache_images.py (özet)
import numpy as np
mm = np.lib.format.open_memmap("data/cache/images_224_gray.npy", mode="w+",
                               dtype=np.uint8, shape=(len(pairs), 224, 224))
# her ZIP için Pool(initializer=init_worker) + imap_unordered(load_resized, ...) → mm[i] = arr
mm.flush()
# pairs.parquet'e 'img_row' sütunu yazılır (önbellekteki satır numarası)
```
```python
# src/data/datasets.py
import numpy as np, torch
from torch.utils.data import Dataset

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMNET_STD  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

class QRMemmapDataset(Dataset):
    def __init__(self, npy_path, rows, labels, imagenet=False, gray_mean=0.5, gray_std=0.5, transform=None):
        self.path, self.rows = npy_path, np.asarray(rows)
        self.y = torch.as_tensor(np.asarray(labels), dtype=torch.float32)
        self.imagenet, self.m, self.s, self.t = imagenet, gray_mean, gray_std, transform
        self.mm = None                       # her DataLoader işçisinde tembel açılır (Windows spawn uyumlu)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        x = torch.from_numpy(np.array(self.mm[self.rows[i]], dtype=np.float32) / 255.0)[None]  # 1×H×W
        if self.t is not None:
            x = self.t(x)                    # E5'te bozulmalar önceden üretilir; burada kullanılmaz
        if self.imagenet:
            x = (x.repeat(3, 1, 1) - IMNET_MEAN) / IMNET_STD
        else:
            x = (x - self.m) / self.s        # m, s: train kümesinden hesaplanır
        return x, self.y[i]
```

### 15.4 Model tanımları
```python
# src/models/image.py
import torch.nn as nn
from torchvision import models as tvm

class CNN3(nn.Module):
    """Yazarın 3 bloklu CNN'i: 32/64/128 filtre, 224×224 gri girdi."""
    def __init__(self, filters=(32, 64, 128), p_drop=0.5):
        super().__init__()
        layers, c_in = [], 1
        for c in filters:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_drop), nn.Linear(c_in, 1))
    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)    # logit

def build_image_model(name):
    if name == "cnn3":
        return CNN3()
    if name == "mnv3s":
        m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    elif name == "effb0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif name == "densenet121":
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1)
        m.classifier = nn.Linear(m.classifier.in_features, 1)
    else:
        raise ValueError(name)
    return _Squeeze(m)

class _Squeeze(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m(x).squeeze(1)
```

URL Transformer'ları için Hugging Face `Trainer` ayarları (yazarın değerleri kalın):
```python
from transformers import TrainingArguments
args = TrainingArguments(
    output_dir=f"outputs/ckpt/{name}_s{seed}",
    learning_rate=5e-5,                    # yazar
    per_device_train_batch_size=32,        # yazar
    per_device_eval_batch_size=256,
    num_train_epochs=5,                    # yazar
    weight_decay=0.01, warmup_ratio=0.06, lr_scheduler_type="linear",
    eval_strategy="epoch", save_strategy="epoch",          # eski sürümlerde: evaluation_strategy
    load_best_model_at_end=True, metric_for_best_model="pr_auc", greater_is_better=True,
    save_total_limit=2, seed=seed, logging_steps=200, report_to=["tensorboard"],
    fp16=(name != "deberta_s"), bf16=(name == "deberta_s"),
    dataloader_num_workers=4,
)
# AutoModelForSequenceClassification(num_labels=2); p_mal = softmax(logits)[:, 1]
# Tokenizer: truncation=True, max_length=128, padding dinamik (DataCollatorWithPadding)
# compute_metrics: sklearn average_precision_score → "pr_auc"
```
Not: BERT-Tiny "uncased"tır, URL'yi küçük harfe çevirir. Büyük/küçük harf bilgisi TF-IDF'te (`lowercase=False`) ve DeBERTa/ModernBERT'te korunur.

### 15.5 Tüm eğitim script'lerinde ortak olması gerekenler
1. **Seed fonksiyonu** (her script'in başında):
   ```python
   import random, numpy as np, torch
   def set_seed(s):
       random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
       torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
   ```
2. **Aynı bölme dosyası:** her script yalnızca `splits/{group,random}_seed42.parquet` okur; kendi içinde bölme yapmaz.
3. **Tahmin dosyası formatı:** `outputs/preds/{model}_s{seed}_{split}.parquet` → sütunlar `sample_id, label, logit, p`. val_A, val_B ve test için ayrı ayrı. Füzyon, bootstrap ve E5 yalnızca bu dosyaları okur.
4. **Checkpoint:** en iyi val_A PR-AUC modeli + son epoch; `config.yaml` kopyası ve git commit hash'i checkpoint klasörüne yazılır.
5. **Kayıt:** TensorBoard (`outputs/tb/`) + her epoch sonunda `metrics.csv` (loss, val_A PR-AUC, F1, süre).
6. **Süre ölçümü:** eğitim ve çıkarım süresi saniye cinsinden kaydedilir (makale Tablo XII ile kıyas).
7. **Windows:** `num_workers > 0` kullanan her script `if __name__ == "__main__":` bloğu içinde çalışmalı; memmap Dataset içinde tembel açılır (§15.3).
8. **AMP:** görüntü modellerinde `torch.autocast("cuda", dtype=torch.float16)` + `GradScaler`.
9. **TF-IDF+LR:** `saga` 660k × 500k matriste yavaş kalırsa `SGDClassifier(loss="log_loss", alpha=…)` ile değiştirilir ve bu değişiklik raporlanır.

### 15.6 Eğitime başlamadan önce yapılacak kontroller
| # | Kontrol | Geçme ölçütü |
|---|---|---|
| 1 | `check_split` (grup bölme) | Hiç assert hatası yok; sınıf oranı kümeler arasında ±1 puan |
| 2 | Görsel kontrol: her sınıftan 16 önbellek görüntüsü + etiketleri bir PNG ızgarasına bas | QR'lar tanınabilir, siyah/boş görüntü yok |
| 3 | Tensör istatistikleri | min/max/mean beklenen aralıkta; NaN yok |
| 4 | **1 batch overfit** (256 örnek, 200 adım) | Eğitim kaybı ≈ 0 → model/kayıp/etiket hattı doğru |
| 5 | **Etiket karıştırma testi** (train etiketleri rastgele permüte, 1 epoch) | Test PR-AUC ≈ pozitif oran (~0.56). Belirgin yüksekse **sızıntı var** |
| 6 | Tahmin dosyaları | Satır sayısı = küme boyutu; `sample_id` tekil ve tüm modellerde aynı küme |
| 7 | Token uzunluğu | train'de p99 ölçülür; `max_length` buna göre 128 veya 256 |

Bu yedi kontrol geçmeden E1–E6 sonuçları raporlanmamalıdır.

---

## 16. Deneme koşusu sonrası düzeltmeler (2026-12-10) **[biz]**

Sınıf başına 2000 örnekli uçtan uca deneme koşusunun (`run_deneme.ps1`) ardından yapılan, **yalnızca uygulama/ortam** düzeltmeleri. Deneme metriklerinin makaleden düşük olması bir kod hatası değildir — tek baskın neden **veri ölçeğidir** (~2.8k eğitim örneği, makalenin 1M+'ına karşı ~250×). Mimariye müdahale **edilmedi**; reproduction sadakati korunur (ek katman / filtre eklenmedi, bkz. değerlendirme aşağıda).

Deneme (makro F1): CNN3 0.59, EfficientNet-B0 0.76, MobileNetV3-S 0.69, BERT-Tiny 0.87, TF-IDF+LR 0.92. Füzyon ≈ yalnız-URL, bootstrap **ΔF1 %95 GA = [0, 0]** → görüntü dalı katkısız. K1 (QR versiyonu) 0.59 ≈ K2 (URL uzunluğu) 0.62 ≈ CNN3 0.59 → "CNN görsel bilgi değil, kodlama vekili öğreniyor" tezini destekler.

### 16.1 transformers 5.x uyumsuzluğu → `load_tokenizer()` + `load_seq_classifier()`
- **Belirti:** `AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")`, **transformers 5.27** altında `Couldn't instantiate the backend tokenizer … need sentencepiece or tiktoken` hatası veriyor. `sentencepiece` **kurulu olsa bile** (0.2.3) oluyor → kök neden eksik paket değil; v5'in yalnızca `vocab.txt` içeren (fast `tokenizer.json`'ı olmayan) eski modellerde slow→fast dönüşümünü yapamaması.
- **Düzeltme:** `src/data` değil `src/train/common.py` içinde sürümden bağımsız `load_tokenizer(ckpt)`: önce `AutoTokenizer`, başarısız olursa `BertTokenizerFast` (WordPiece'i doğrudan `vocab.txt`'ten kurar). DeBERTa-v3 / ModernBERT kendi `tokenizer.json`'ını getirdiği için ilk denemede geçer; yalnızca BERT ailesinde yedeğe düşülür. Yedek de patlarsa **özgün hata yeniden fırlatılır** (yanlış tokenizer sessizce dönmez).
- **Aynı sorun modelde:** `AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny")` de aynı eksik config yüzünden `Unrecognized model … model_type key` hatası veriyor (tokenizer geçtikten *sonra*, model yüklenirken). `load_seq_classifier(ckpt, num_labels)` aynı deseni uygular: `AutoModel` başarısız olursa `BertConfig`/`BertForSequenceClassification` ile doğrudan `config.json`'dan yükler.
- **Kullanan:** `src/train/url.py` (U1–U3, K3; **hem tokenizer hem model** artık common.py'den) ve `scripts/08_checks.py` (yalnız token_p99). Böylece §15.6'daki 7. kontrol artık hata vermez ve temiz/ön-belleksiz bir ortamda URL eğitimi (step 10) güvenle çalışır.
- requirements.txt zaten `transformers>=4.48` diyor; sürümü sabitlemek yerine **kod seviyesinde dayanıklılık** tercih edildi (çalışan kurulumu bozmamak için).

### 16.2 GPU'da torch CPU-wheel otomatik onarımı (`run_all.ps1`)
- **Belirti:** venv'de `torch==…+cpu` kuruluysa (`nvidia-smi` olsa bile) eğitim CPU'ya düşer; deneme koşusunda olan buydu.
- **Düzeltme:** `nvidia-smi` varken `torch.cuda.is_available()` False dönerse betik, CUDA wheel'iyle (varsayılan `cu128`, `-TorchIndexUrl` ile değişir) torch/torchvision'ı `--force-reinstall` ile yeniden kurar; `pip_install.done` marker'ına bakmaz. Ardından CUDA yeniden doğrulanır. 12 GB VRAM (RTX 3060) tüm modeller için yeterlidir (§8, §15.1).

### 16.3 Mimari ekleme değerlendirmesi (ara katman / rastgele dağılım / öğrenme katmanı)
Deneme sonrası "daha iyi sonuç için katman/filtre ekleyelim mi?" sorusu değerlendirildi; **eklenmedi**, gerekçeler:
- **CNN'e ek katman:** Hayır. Makalenin "basic CNN"i yeniden üretiliyor; ayrıca daha derin ağlar (EfficientNet-B0, MobileNetV3) zaten denendi ve tavana takıldı — sorun kapasite değil, **sinyal yok** (silhouette 0.002). Katman eklemek yalnızca URL-uzunluğu vekiline overfit eder.
- **URL "öğrenme katmanı":** bert-tiny'ye katman yerine, **zaten planlı DeBERTa-v3 / ModernBERT'i açmak** (makale: 0.99). Tokenizer düzeltmesi (§16.1) bunu mümkün kılar.
- **Füzyon katmanı:** zaten var (MLP 2→16→1 + LR-stacker, §5.3). Görüntü dalında sinyal olmadığından büyütmek faydasız.
- **Rastgele dağılım (rastgele bölme):** yalnızca E4 karşılaştırması olarak kalır; **ana bölme yapılmaz** (alan adı sızıntısı %16 → metrik şişmesi). Grup bölmenin daha düşük sayıları beklenen ve doğru olandır.
- **Asıl kaldıraç veri ölçeğidir;** hiçbir ara katman 250× farkı kapatmaz. Önce tam/orta ölçek koşulur, sonra karar verilir.

---

## 17. Tam veri koşusu (v1) incelemesi sonrası düzeltmeler (2026-12-24) **[biz]**

v1 sonuçları (`work/`, seed 42) incelendi; aşağıdaki değişiklikler §4.1/§4.2/§7'deki ilgili değerlerin **yerine geçer**. Tüm değerler `configs/default.yaml`'dadır.

### 17.1 Tespit edilen sorunlar (v1 kanıtı)
| Sorun | Kanıt (v1) |
|---|---|
| mnv3s/effb0 aşırı öğrenme | effb0 train loss 0.41 → 0.06, val_A PR-AUC en iyi 5. epoch (0.963) sonra düşüyor; mnv3s aynı desen |
| cnn3 kararsız | sabit lr 1e-3, zamanlayıcı yok; val_A F1 epoch'lar arası 0.65–0.84 |
| BERT-tiny hafif aşırı öğrenme | eval_loss 2. epoch 0.083 → 5. epoch 0.094; erken durdurma yok |
| Görüntü modeli piksel artefaktı ezberi | E5: blur σ=0.5 → CNN3 F1 0.83 → 0.24; downscale 0.75 → 0.05 (tahminler "benign"e çöküyor) |
| Kümeler kıyaslanamaz | test'in %10.5'i tek IP (87.120.115.240, hep malicious), val_A %9.2 youtube.com, val_B %8.8 facebook.com; TF-IDF val_B FP'lerinin 3476/4838'i facebook.com → val_B F1 0.938, test 0.981 |
| `08_checks` geçersiz | `head(n)` + `sample_id` sıralı (önce `ben_`) → örneklerin hepsi benign; etiket karıştırma `pos_rate=0.0` |
| Bootstrap anlamsız | soft voting `w*=0` → füzyon = yalnız-URL → ΔF1 = [0, 0] zorunlu; stacker'lar test edilmemiş |
| Dejenere ayarlı eşik | max-F1 eşiği K1/K2'de her şeyi pozitif diyor (FPR=1.0), CNN3'te FPR %21 |
| Tek seed | `seeds: [42,43,44]` tanımlı ama kullanılmıyor → varyans bilinmiyor |
| Sınırlılık (raporlanmalı) | benign URL'lerin %91'i şemasız, malicious'ın %38'i; yalnızca "şema var mı" ROC 0.77–0.80. K3 BERT'in buna dayanmadığını gösteriyor (0.9796 vs 0.9801) ama QR ham metni kodladığı için görüntü dalı bunu kullanabilir |

### 17.2 Değişiklikler
- **Bölme (`src/data/split.py`, `data.large_group`):** ≥5000 örnekli eTLD+1 grupları (8 grup, 66,706 satır, ~%6.8) **yalnızca train'e** konur; kalanlar eskisi gibi StratifiedGroupKFold. **Hiç veri atılmaz** (grup başına üst sınır/cap uygulanmadı). Simülasyon: val/test'te en büyük grup payı %9–10.5 → ~%3. Bedeli: train pozitif oranı ~0.556, val/test ~0.585 (≈3 puan fark); bu yüzden ±1 puan kontrolü yalnızca val_A/val_B/test arasında yapılır. `policy: none` eski davranış.
- **Görüntü (`src/train/image.py`, `src/models/image.py`):** tüm modellerde cosine (+warmup) zamanlayıcı; cnn3 AdamW wd 1e-4; mnv3s/effb0/densenet121: lr 1e-4, wd 0.05, baş dropout 0.4, label smoothing 0.1, patience 2; early stopping `min_delta=1e-4`, eşitlikte düşük val_A kaybı tercih edilir; her epoch `val_A_loss` ve `lr` loglanır.
- **Augmentation (`image.augment`, varsayılan KAPALI):** yalnızca train loader'ında, bölmeden sonra, her epoch anlık; diske kopya yazılmaz, val/test asla artırılmaz. Yalnızca QR içeriğini koruyan dönüşümler (ölçek 0.90–1.0, ±%3 kaydırma — sessiz bölge içinde, blur σ 0.2–0.8, gürültü σ≤0.03, kontrast/parlaklık); ayna/döndürme yok. Ana deney kapalı (§4.1 gerekçesi: karşılaştırılabilirlik + E5 tasarımı). Varyant: `--augment` / `run_all.ps1 -AugVariant` → `<model>_aug` (E5 de ayrıca koşulur). Not: artırmalı varyantın E5 blur/gürültü sonuçları kısmen eğitim dağılımı içindedir; böyle raporlanmalı.
- **URL (`src/train/url.py`):** `EarlyStoppingCallback(patience=1)` (val_A PR-AUC), `label_smoothing_factor=0.05`, `eval_history` metrik JSON'una yazılır; `--column url_text` artık ana modelin üzerine yazmaz (`_<sütun>` eki).
- **TF-IDF:** `C_grid` [0.1, 1, 10, 30, 100] (v1'de C=10 ızgara sınırındaydı); ızgara sonucu ve `C_at_grid_edge` JSON'a yazılır.
- **Eşikler (`src/eval/metrics.py`):** `tau_fpr` = val_A'da FPR ≤ `fpr_target` (%1) koşulunu sağlayan en küçük eşik; tüm modeller/füzyonlar `tau_0.5`, `tau_tuned`, `tau_fpr` raporlar.
- **Kontroller (`scripts/08_checks.py`):** sınıf-dengeli rastgele örnek; tek sınıflı örnekte assert.
- **Koşu (`run_all.ps1`):** `-Seeds 42,43,44` (model adımları `_s<seed>` ekli; K3/E4/E5 ilk seed ile), bootstrap üç füzyon yöntemi için, `-RerunFrom 05_split` (06_cache'i korur), özet: `results_summary_seeds.csv` (ortalama ± std) + `results_summary_all.csv` (tüm kümeler) + kümeler arası tutarlılık tablosu. v1 özetinin `tau_star` hatası (ayarlı eşik hiç yazılmıyordu) giderildi.

### 17.3 Yeniden koşu
```
# önce v1 çıktısını yedekleyin: work\outputs -> work\outputs_v1
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Seeds 42,43,44 -RerunFrom 05_split
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Seeds 42,43,44 -AugVariant   # (opsiyonel) artırma varyantı
```
Bölme değiştiği için v1 sayıları v2 ile doğrudan kıyaslanamaz (test artık dev IP grubunu içermiyor; beklenen: test biraz düşer, val_A/val_B/test birbirine yaklaşır).

## 18. v2 tam koşu (seed 424344) incelemesi sonrası düzeltmeler (2026-12-25) **[biz]**

### 18.1 Bulgular
| Bulgu | Kanıt (v2, test) | Durum |
|---|---|---|
| 3 seed yerine tek seed koştu | `-File` ile `-Seeds 42,43,44` tek metin geldi; `[int[]]` dönüşümü virgülleri binlik ayırıcı sayıp **424344** yaptı → `n_seeds=1`, std NaN | düzeltildi (`[string[]]` + elle ayrıştırma) |
| Aşırı öğrenme | yok: cnn3 15. epoch train 0.36 / val 0.42 (hâlâ iyileşiyor); effb0 6. epoch'ta durdu (en iyi 4); mnv3s en iyi 5; BERT eval_loss 0.183–0.190 sabit | — |
| Kümeler arası tutarlılık | tüm modellerde val_A/val_B/test F1 farkı < 2 puan (BERT val_B FPR 0.065 vs 0.043) | — |
| Görüntü modelleri şema artefaktını okuyor | CNN3 skoru `had_scheme`'i ROC **0.945** ile, etiketi 0.897 ile ayırıyor; şemasız alt kümede ROC 0.79. Sınıflar arasında render farkı yok (sessiz bölge, gri oranı, keskinlik AUC 0.50–0.54) → fark kodlanan içerikte | K3-img kontrolü eklendi |
| Füzyon katkısı yok | soft voting w\*=0 (w↑ → val_A PR-AUC monoton ↓) = BERT; LR stacker ΔF1 +0.0017 [0.0007, 0.0027] ama ΔPR-AUC −0.0020 [−0.0029, −0.0014], R@%1FPR 0.941→0.888 (eşik kayması); MLP ΔF1 GA 0'ı içeriyor | raporda yorum |
| E5 çöküşü | decode oranı 1.0 iken CNN3 F1 blur σ=1 → 0.06, downscale 0.75 → 0.17; sistem eğrisi düz çünkü w\*=0; `-AugVariant` koşulmadı | aug varyantı ucuzlatıldı |
| K1/K2 dejenere τ\* | FPR=1.0, F1=0.738 (= test pozitif oranı 0.585'in her-şey-pozitif F1'i) | özet tabloda N/A |
| Overfit kontrolü "KALDI" | 256 örnek, mini-batch, dropout 0.5, 200 adım → 0.685. Kontrol zayıftı (hat değil): gerçek QR örnekleriyle CPU denemesinde 32 örnek/tam batch/dropout kapalı 300 adımda kayıp 0.006, doğruluk 1.0 | düzeltildi |

### 18.2 Değişiklikler
- **`run_all.ps1`:** `-Seeds` artık `[string[]]`; `42,43,44`, `"42 43 44"` biçimleri hem `-File` hem doğrudan çağrıda doğru ayrışır, seed listesi başta yazdırılır. `-AugVariant` yalnızca füzyon görüntü modeli (cnn3) ve ilk seed için artırmalı model eğitir. Özet: dejenere eşik satırları `degenerate=True` + eşiğe bağlı metrikler N/A; K3-img tablosu; E5 dosyaları yalnızca istenen seed'lerden; `results_summary.txt` UTF-8 (PS 5.1 `Tee-Object` UTF-16 yazıyordu).
- **`src/eval/metrics.py`:** `compute()` çıktısına `degenerate` alanı.
- **`src/train/controls.py`:** K3-img — görüntü modelleri (+ karşılaştırma için `tfidf_lr`, `bert_tiny`) için `roc_label`, `roc_score_to_scheme`, `roc_scheme_only_to_label` ve şemalı/şemasız alt kümelerde n, pozitif oran, ROC, PR-AUC, F1, FPR → `controls_s<seed>.json` içinde `K3img_<model>`. Yorum: `roc_score_to_scheme > roc_label` → model şemayı etiketten iyi ayırıyor (kısayol).
- **`scripts/08_checks.py`:** GPU'da çalışır, ilerleme yazar; overfit testi 32 dengeli örnek, tam batch, dropout kapalı, 300 adım, eval-modu kaybı + doğruluk (`overfit_ok`: kayıp < 0.1 ve doğruluk ≥ 0.99).

### 18.3 Koşu (lab PC) — karar: tek seed, 42
Ekip tek seed ile devam etmeye ve seed değerini 42 yapmaya karar verdi (2026-12-25). 424344 sonuçları geçerli bir koşudur ama
rapordaki dosya adları ve metin seed 42'ye göre yazıldığından tüm model adımları seed 42 ile yeniden koşulur. Bölme, önbellek ve
decode adımları değişmez (atlanır). 424344 çıktıları `work\outputs` içinde kalır; özet yalnızca istenen seed'i okur.
```powershell
cd C:\esra\quising
git pull
# 1) eski v1 (_s42) çıktılarını arşive taşı: yeni seed-42 koşusu aynı adları kullanacak
$o = "work\outputs"; $arc = "work\outputs_v1_s42"
foreach ($d in "metrics", "preds", "figures") { New-Item -ItemType Directory -Force "$arc\$d" | Out-Null }
Get-ChildItem "$o\metrics" -File | Where-Object { $_.BaseName -match '_s42$' } | Move-Item -Destination "$arc\metrics"
Get-ChildItem "$o\preds"   -File | Where-Object { $_.BaseName -match '_s42_(val_A|val_B|test)$' } | Move-Item -Destination "$arc\preds"
if (Test-Path "$o\figures\e5_curves.png") { Move-Item "$o\figures\e5_curves.png" "$arc\figures" }
# 2) düzeltilen eğitim öncesi kontroller yeniden koşsun
Remove-Item "work\_steps\07_checks.done" -ErrorAction SilentlyContinue
# 3) seed 42 (varsayılan; -Seeds vermeye gerek yok) + artırmalı CNN3
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -AugVariant
```
Log başında `Seed listesi: 42` görülmelidir. Süre tahmini ≈ 10.5 saat (cnn3 2.5 + mnv3s 1 + effb0 2.2 + TF-IDF/BERT 0.8 +
K3/E4/E5 1.0 + artırmalı cnn3 ve E5'i ~3); `-AugVariant` olmadan ≈ 7.5 saat.
