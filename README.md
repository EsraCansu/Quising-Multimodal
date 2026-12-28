# Multimodal Detection of QR-Code Phishing (Quishing)

Late fusion of QR-image and decoded-URL classifiers on the **CIC-Trap4Phish 2025** dataset.

Course project for **Network Security**, Sivas University of Science and Technology.
Instructor: Assoc. Prof. Dr. Halit Bakır. Students: Esra Cansu, Zeynep Özmen.

- Full report: [Quishing_Network_Security_Report.docx](Quishing_Network_Security_Report.docx)
- Implementation plan and change log (Turkish): [implementation.md](implementation.md)
- All hyperparameters, data processing, augmentation, fusion weights and calibration (Turkish): [EXPERIMENT_DETAILS.md](EXPERIMENT_DETAILS.md)
- Code and per-script usage: [codes/](codes/) ([codes/README.md](codes/README.md))
- Results of the final run (seed 42): [results/](results/)

## 1. Goal

A quishing attack hides a malicious link inside a QR code, so the URL is invisible to e-mail gateways, URL reputation
and link rewriting, and the victim usually scans it with a personal phone outside the corporate network. This project
builds and evaluates a reproducible detector that

1. decodes the QR image and classifies the **URL**,
2. classifies the **QR image** itself,
3. combines both with **decision-level late fusion**, and
4. measures, without data leakage, whether the image adds anything beyond the URL.

Research questions:

- **RQ1** How well can quishing be detected from the image alone and from the URL alone?
- **RQ2** Does late fusion give a statistically significant gain over the best single model?
- **RQ3** How much does a random (domain-leaking) split overestimate performance?
- **RQ4** How robust are image-based detection and QR decoding to blur, down-scaling and noise?

## 2. What was implemented

![Pipeline](results/figures/fig2_pipeline.png)

| Stage | Details |
|---|---|
| Data | 1,005,738 QR PNGs; three-stage decoder (OpenCV → WeChat → zxing-cpp); URL verified against the index; cleaning and de-duplication → **984,556** QR–URL pairs |
| Split | eTLD+1 (registered domain) grouped split: train 709,199 / val_A 91,783 / val_B 91,783 / test 91,791; domains with ≥ 5,000 samples go to train only; no domain appears in two sets |
| Image models | CNN3 (3-block CNN, from scratch), MobileNetV3-Small, EfficientNet-B0 (ImageNet-pretrained), 224×224; optional content-preserving augmentation (`-AugVariant`) |
| URL models | Character 3–5-gram TF-IDF + Logistic Regression; fine-tuned BERT-Tiny |
| Over-fitting control | LR scheduling, weight decay, dropout, label smoothing, early stopping on val_A |
| Fusion | Temperature scaling; weighted soft voting (w tuned on val_A); MLP stacker (2→16→1) and LR stacker trained on val_B |
| Thresholds | τ = 0.5, τ\* (max-F1 on val_A), τ_fpr (FPR ≤ 1 % on val_A); the test set is never used for any choice |
| Metrics | Accuracy, precision, recall, F1, macro-F1, FPR, PR-AUC, ROC-AUC, recall at 1 % FPR, ECE |
| Statistics | Domain-cluster bootstrap (B = 1,000) for ΔF1 and ΔPR-AUC with 95 % CIs |
| Controls | K1 (QR version only), K2 (URL length only), K3 (URL model without scheme), K4 (per QR version), K3-img (scheme-stratified image results) |
| Experiments | E1 image-only, E2 URL-only, E3/E6 fusion, E4 grouped vs random split, E5 robustness (20,000 test images) |

Run everything on a CUDA machine with:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Seeds 42 -AugVariant
```

Every step writes a `.done` marker under `work/_steps`, so a rerun resumes where it stopped.

## 3. Results (test set, seed 42)

All numbers come from a single training run with seed 42 on the eTLD+1-grouped test set (91,791 samples,
58.5 % malicious). Raw files are in [results/metrics/](results/metrics/) and the printed summary in
[results/results_summary_s42.txt](results/results_summary_s42.txt).

### 3.1 Image-only detection (E1, τ = 0.5)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | FPR | Recall@1%FPR |
|---|---|---|---|---|---|---|---|
| CNN3 | 0.8169 | 0.8527 | 0.8302 | 0.8413 | 0.9331 | 20.18 % | 0.4687 |
| MobileNetV3-Small | 0.8388 | 0.8627 | 0.8615 | 0.8621 | 0.9452 | 19.31 % | 0.5337 |
| EfficientNet-B0 | 0.8629 | 0.8834 | 0.8820 | 0.8827 | 0.9570 | 16.39 % | 0.5952 |
| CNN3 + aug. | 0.7955 | 0.8409 | 0.8020 | 0.8210 | 0.9155 | 21.36 % | 0.4078 |
| MobileNetV3-Small + aug. | 0.8403 | 0.8699 | 0.8547 | 0.8622 | 0.9473 | 17.99 % | 0.5706 |
| EfficientNet-B0 + aug. | 0.8606 | 0.8856 | 0.8747 | 0.8801 | 0.9572 | 15.91 % | 0.5963 |

### 3.2 URL-only detection (E2, τ = 0.5)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | FPR | Recall@1%FPR |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.9697 | 0.9789 | 0.9690 | 0.9739 | 0.9967 | 2.94 % | 0.9366 |
| BERT-Tiny | 0.9730 | 0.9738 | 0.9803 | 0.9770 | 0.9976 | 3.72 % | 0.9482 |

### 3.3 Late fusion (E3/E6, image CNN3 + URL BERT-Tiny, τ = 0.5)

| Method | F1 | PR-AUC | FPR | Recall@1%FPR | Parameters |
|---|---|---|---|---|---|
| Best single model (BERT-Tiny) | 0.9770 | 0.9976 | 3.72 % | 0.9482 | — |
| Weighted soft voting | 0.9770 | 0.9976 | 3.72 % | 0.9482 | w* = 0.00 |
| MLP stacker | 0.9786 | 0.9973 | 2.21 % | 0.9547 | 2→16→1 |
| LR stacker | 0.9782 | 0.9960 | 3.37 % | 0.9205 | coef (img, url) = (0.63, 0.92) |
| MLP stacker, CNN3 + aug. | 0.9789 | 0.9973 | 2.21 % | 0.9547 | 2→16→1 |
| LR stacker, CNN3 + aug. | 0.9780 | 0.9958 | 3.47 % | 0.9332 | coef = (0.62, 0.95) |

![Soft-voting weight curve](results/figures/fig7_w_curve.png)

### 3.4 Is the fusion gain significant? (domain bootstrap, B = 1,000)

| Fusion method | ΔF1 | ΔF1 95% CI | ΔPR-AUC | ΔPR-AUC 95% CI | Verdict |
|---|---|---|---|---|---|
| Weighted soft voting | +0.0000 | [+0.0000, +0.0000] | +0.0000 | [+0.0000, +0.0000] | No (identical to URL model) |
| MLP stacker | +0.0016 | [+0.00005, +0.0034] | -0.0004 | [-0.0006, -0.0002] | ΔF1 > 0; ΔPR-AUC < 0 |
| LR stacker | +0.0012 | [+0.0006, +0.0019] | -0.0017 | [-0.0022, -0.0012] | ΔF1 > 0; ΔPR-AUC < 0 |

### 3.5 Operating points

| Model | Threshold | τ | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|
| BERT-Tiny | τ = 0.5 | 0.500 | 0.9738 | 0.9803 | 0.9770 | 3.72 % |
| BERT-Tiny | τ∗ (max-F1) | 0.653 | 0.9771 | 0.9784 | 0.9777 | 3.23 % |
| BERT-Tiny | τ_fpr (FPR ≤ 1 %) | 0.951 | 0.9933 | 0.9450 | 0.9686 | 0.90 % |
| Best fusion (MLP) | τ = 0.5 | 0.500 | 0.9842 | 0.9732 | 0.9786 | 2.21 % |
| Best fusion (MLP) | τ∗ (max-F1) | 0.369 | 0.9772 | 0.9798 | 0.9785 | 3.22 % |
| Best fusion (MLP) | τ_fpr (FPR ≤ 1 %) | 0.895 | 0.9939 | 0.9491 | 0.9710 | 0.82 % |

### 3.6 Shortcut controls

| Control | PR-AUC | ROC-AUC | F1 (τ = 0.5) | Compared with |
|---|---|---|---|---|
| K1 — QR version only | 0.6646 | 0.6059 | 0.7168 | Image models (Table 12) |
| K2 — URL length only | 0.7211 | 0.6492 | 0.6692 | Image models (Table 12) |
| K3 — BERT-Tiny without scheme | 0.9972 | 0.9959 | 0.9753 | BERT-Tiny (Table 13) |

K3-img (image and URL models split by whether the encoded URL has a scheme):

| Model | ROC-AUC (label) | ROC-AUC (score → scheme) | ROC-AUC no scheme | ROC-AUC with scheme | F1 no scheme | F1 with scheme |
|---|---|---|---|---|---|---|
| CNN3 | 0.8947 | 0.9453 | 0.7866 | 0.8829 | 0.6195 | 0.9456 |
| MobileNetV3-Small | 0.9130 | 0.8841 | 0.8250 | 0.8874 | 0.6832 | 0.9506 |
| EfficientNet-B0 | 0.9340 | 0.8478 | 0.8742 | 0.9149 | 0.7465 | 0.9526 |
| TF-IDF + LR | 0.9949 | 0.8328 | 0.9924 | 0.9928 | 0.9526 | 0.9857 |
| BERT-Tiny | 0.9965 | 0.8468 | 0.9950 | 0.9941 | 0.9568 | 0.9883 |

### 3.7 Grouped vs random split (E4, TF-IDF + LR)

| Split | Test domains seen in training | F1 | PR-AUC | FPR |
|---|---|---|---|---|
| eTLD+1 group split | 0.0 % | 0.9739 | 0.9967 | 2.94 % |
| Random stratified split | 41.3 % | 0.9853 | 0.9987 | 1.50 % |
| Difference (random − group) |  | +0.0114 | +0.0020 | -1.44 pp |

### 3.8 Robustness to image corruptions (E5, 20,000 test images)

| Corruption | Level | Decode rate | CNN3 F1 | CNN3 PR-AUC | CNN3 + aug. F1 | System F1 |
|---|---|---|---|---|---|---|
| Clean | — | 100.00 % | 0.8397 | 0.9336 | 0.8198 | 0.9773 |
| Gaussian blur | σ = 0.5 | 100.00 % | 0.6829 | 0.8425 | 0.8124 | 0.9773 |
| Gaussian blur | σ = 1.0 | 100.00 % | 0.0425 | 0.6694 | 0.7632 | 0.9773 |
| Gaussian blur | σ = 2.0 | 99.89 % | 0.0102 | 0.5786 | 0.0815 | 0.9765 |
| Gaussian blur | σ = 3.0 | 95.45 % | 0.0000 | 0.5884 | 0.0278 | 0.9458 |
| Down-scaling | 0.75 | 100.00 % | 0.0557 | 0.6445 | 0.7675 | 0.9773 |
| Down-scaling | 0.50 | 100.00 % | 0.0557 | 0.6651 | 0.7702 | 0.9773 |
| Down-scaling | 0.25 | 99.79 % | 0.0148 | 0.6110 | 0.3885 | 0.9756 |
| Gaussian noise | σ = 0.05 | 100.00 % | 0.8294 | 0.9269 | 0.8178 | 0.9773 |
| Gaussian noise | σ = 0.10 | 100.00 % | 0.7081 | 0.8914 | 0.8112 | 0.9773 |
| Gaussian noise | σ = 0.20 | 98.67 % | 0.0950 | 0.6618 | 0.7662 | 0.9708 |

![E5 robustness](results/figures/fig8_e5.png)

### 3.9 Consistency across evaluation sets (F1, τ = 0.5)

| Model | val_A F1 | val_B F1 | test F1 | FPR val_A / val_B / test |
|---|---|---|---|---|
| CNN3 | 0.8291 | 0.8485 | 0.8413 | 21.3 / 19.2 / 20.2 % |
| MobileNetV3-Small | 0.8495 | 0.8680 | 0.8621 | 20.8 / 18.1 / 19.3 % |
| EfficientNet-B0 | 0.8661 | 0.8877 | 0.8827 | 19.0 / 15.7 / 16.4 % |
| TF-IDF + LR | 0.9727 | 0.9724 | 0.9739 | 3.3 / 4.1 / 2.9 % |
| BERT-Tiny | 0.9764 | 0.9765 | 0.9770 | 3.7 / 4.0 / 3.7 % |
| Best fusion (MLP) | 0.9764 | 0.9791 | 0.9786 | 2.4 / 2.3 / 2.2 % |

### 3.10 Comparison with Nejati et al. [2] (macro-averaged, test set)

| Model | Input | [2] P | [2] R | [2] F1 | This work P | This work R | This work F1 |
|---|---|---|---|---|---|---|---|
| Basic CNN [2] / CNN3 | Image | 0.9301 | 0.8401 | 0.8828 | 0.8112 | 0.8142 | 0.8125 |
| MobileNetV3-Small | Image | n/e | n/e | n/e | 0.8340 | 0.8342 | 0.8341 |
| EfficientNet-B0 | Image | n/e | n/e | n/e | 0.8588 | 0.8590 | 0.8589 |
| TF-IDF + LR | URL | n/e | n/e | n/e | 0.9680 | 0.9698 | 0.9688 |
| BERT-Tiny | URL | 0.9856 | 0.9860 | 0.9858 | 0.9729 | 0.9715 | 0.9722 |
| DeBERTa-v3 | URL | 0.9917 | 0.9924 | 0.9920 | n/r | n/r | n/r |
| ModernBERT | URL | 0.9939 | 0.9922 | 0.9930 | n/r | n/r | n/r |
| DeepSeek-R1 (Distill-Qwen) | URL | 0.9606 | 0.9611 | 0.9609 | n/r | n/r | n/r |

n/e = not evaluated in [2]; n/r = not run in this work. [2] does not use a domain-grouped split, so the
comparison is indicative only. Our lower scores are mainly due to the stricter domain-grouped split (Section 3.7).

## 4. Key findings

- **RQ1.** The URL carries almost all of the signal: BERT-Tiny reaches F1 0.977 and PR-AUC 0.998 on unseen domains,
  and TF-IDF + LR is almost as good (F1 0.974, FPR 2.9 %). The best image model, EfficientNet-B0, reaches F1 0.883 with
  a 16 % false-alarm rate, and K3-img shows that much of it comes from reading the URL scheme encoded in the QR bits.
- **RQ2.** No meaningful gain. Soft voting gives the image weight 0. The stackers raise F1 by at most 0.0016 but lower
  PR-AUC significantly; the MLP's gain is mainly an operating-point shift (FPR 2.2 % vs 3.7 %).
- **RQ3.** A random split inflates F1 by 1.1 points and halves the FPR, because 41.3 % of test domains also appear in
  training.
- **RQ4.** QR decoding stays above 95 % under every tested corruption, so the decode-then-classify system keeps
  F1 ≈ 0.977. The plain CNN3 collapses at blur σ = 1 (F1 0.04); augmentation keeps it at about 0.76.

## 5. Future work

- Web prototype: upload a QR image or enter a URL and get a calibrated risk score without visiting the link.
- Larger URL models (DeBERTa-v3, ModernBERT) under the same grouped split.
- Signals beyond the URL string: redirect chains, domain age, WHOIS/DNS/TLS, landing-page content.
- Camera photos of printed QR codes, and several training seeds for run-to-run variance.

## 6. Repository layout

| Path | Content |
|---|---|
| `codes/` | Pipeline code (`scripts/`, `src/`, `configs/default.yaml`) |
| `run_all.ps1` | One-command run of the whole pipeline on the lab PC |
| `results/` | Final seed-42 metrics (JSON/CSV), summary and figures |
| `EXPERIMENT_DETAILS.md` | Hyperparameters, data processing, fusion weights and calibration |
| `implementation.md` | Detailed plan and change log (Turkish) |
| `Quishing_Network_Security_Report.docx` | Course report |

Note: `results/metrics/pretrain_checks.json` is from the old over-fit check configuration; rerun step 07 with the
current `run_all.ps1` to regenerate it.

## References

1. Microsoft Threat Intelligence, "Email threat landscape: Q2 2026 trends and insights," Microsoft Security Blog, Jul. 2026.
2. F. Nejati et al., "CIC-Trap4Phish: A unified multi-format dataset for phishing and quishing attachment detection," arXiv:2602.09015v3, 2026. https://doi.org/10.48550/arXiv.2602.09015
3. H. Almousa and S. A. Alsuhibany, "QR code security: An adaptive retraining approach for dynamic URL-based threat detection," Scientific Reports, vol. 16, 13143, 2026.
4. Y. Tashtoush, M. Khashim, and N. Alsaedi, "Comparing machine learning and deep learning models for QR code phishing detection," Proc. Cyber-AI, IEEE, 2025.
5. Canadian Institute for Cybersecurity, "CIC-Trap4Phish 2025 dataset," University of New Brunswick, 2025. https://www.unb.ca/cic/datasets/trap4phish2025.html
6. A. Howard et al., "Searching for MobileNetV3," ICCV, 2019; M. Tan and Q. V. Le, "EfficientNet," ICML, 2019.
7. I. Turc et al., "Well-read students learn better" (BERT-Tiny), arXiv:1908.08962, 2019.
8. C. Guo et al., "On calibration of modern neural networks," ICML, 2017; B. Efron and R. Tibshirani, *An Introduction to the Bootstrap*, 1993.

The full reference list (14 entries) is in the report.

## License and ethics

The dataset is public, sanitised and licensed CC BY-NC 4.0 for non-commercial research. The pipeline treats URLs only
as text and never resolves or visits them.
