# QR + URL çok modlu quishing tespiti — kod

`../implementation.md` planının uygulaması. **Tüm parametreler `configs/default.yaml`'dadır**; betikler başka yerde sabit değer tutmaz.
Veri: `D:/qr_codes`, `D:/URL_DATASET_STRING_ONLY` (yollar yaml'da). Çalışma klasörü: `D:/codes/work` (env `QUISHING_WORK` ile değişir).

Hızlı yol: [pipeline.ipynb](pipeline.ipynb) (`SMOKE=True` ile küçük örnekte hattı doğrular, `False` ile tam veri).

```
python -m scripts.check_env
python -m scripts.00_audit                      # ham veri denetimi
python -m scripts.01_index  [--limit N]         # sample_id, zip üyesi
python -m scripts.02_decode --workers 15        # OpenCV -> WeChat -> zxing-cpp, devam ettirilebilir
python -m scripts.03_build                      # url sütunları + dedup
python -m scripts.06_split  --seed 42           # eTLD+1 grup bölme (+ rastgele, E4)
python -m scripts.07_cache_images --size 224    # memmap önbellek (~47.5 GB, lab PC)
python -m scripts.08_checks                     # §15.6 kontrolleri
python -m src.train.image --model cnn3|mnv3s|effb0|densenet121 --seed 42       # E1
python -m src.train.tfidf_lr ;  python -m src.train.url --model bert_tiny      # E2 (+ deberta_s, modernbert)
python -m src.train.controls                    # K1, K2, K4   (K3: url.py --column url_noscheme)
python -m src.fusion.run --img cnn3 --url bert_tiny                            # E3/E6
python -m src.eval.bootstrap --img cnn3 --url bert_tiny --fusion soft_voting   # %95 GA
python -m src.robustness.run --img cnn3 --url bert_tiny                        # E5
```

Düzeltilen veri hatası: benign ZIP hem `QR_All_benign/qrs` hem `QR_All_Malicious/qrs` içerir ve dosya adları çakışır;
bu yüzden PNG eşlemesi `(klasör, dosya adı)` ile yapılır ([src/data/qr_io.py](src/data/qr_io.py)). Rapordaki "1,005,738 PNG" sayısı bundan kaynaklanır.
