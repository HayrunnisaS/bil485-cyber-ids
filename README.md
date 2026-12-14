# BIL485 — 1D-CNN + Bi-LSTM + Attention ile Ağ Trafiği Saldırı Tespiti (AI-SOC)

Bu proje, **UNSW-NB15** ağ trafiği veri seti üzerinde 10 ardışık ağ paketinden oluşan zaman pencereleri (`seq_len = 10`, `193` özellik, `10` trafik sınıfı) kullanarak çok sınıflı siber saldırı tespiti gerçekleştiren uçtan uca bir derin öğrenme uygulamasıdır.

---

## 1. Proje Katkısı ve Özgünlük

UNSW-NB15 literatürde yaygın olarak kullanılan standart bir benchmark veri setidir. Bu çalışmanın temel katkıları şunlardır:
1. **Ardışık Akış Pencereleme (`seq_len = 10`):** Tekil paket/kayıt bazlı statik sınıflandırma yerine, ardışık 10 ağ paketini zamansal bir dizi olarak modelleyen pencere yapısı.
2. **Hibrit Derin Öğrenme Mimarisi (`1D-CNN + Bi-LSTM + Additive Attention`):** Yerel öznitelik örüntülerini yakalayan 1D evrişim katmanları, çift yönlü zamansal bağlamı öğrenen Bi-LSTM katmanları ve zaman adımlarına farklı ağırlıklar ($\alpha_{tj}$) atayan Additive Attention mekanizmasının birleşimi.
3. **Ölçülebilir Performans ve SOC Analiz Arayüzü:** Sınıf dengesizliğini gizlemeyen sınıf bazlı metrik raporlaması, tek pencere çıkarım gecikmesi (`ms/pencere`) ölçümü ve Gradio tabanlı etkileşimli Siber Güvenlik Operasyon Merkezi (SOC) analiz konsolu.

---

## 2. Veri Ön İşleme ve Veri Sızıntısı (Data Leakage) Önlemleri

* **Ayrı Eğitim ve Test Bölünmesi:** Veri seti hazır olarak ayrılmış `UNSW_NB15_training-set.csv` ve `UNSW_NB15_testing-set.csv` dosyalarından yüklenmiştir.
* **Sızıntısız Ölçekleme:** Kategorik değişkenler (`proto`, `service`, `state`) hizalanarak One-Hot Encoding ile sayısallaştırılmış; `StandardScaler` **yalnızca eğitim setine `fit` edilmiş**, test setine yalnızca `transform` olarak uygulanmıştır.
* **Çakışmasız Pencereleme (`step = seq_len`):** Eğitim ve test kümeleri birleştirilip rastgele bölünmemiş; her iki küme kendi içinde çakışmasız (`step = 10`) ardışık pencerelere dönüştürülmüştür (`Train: (8233, 10, 193)`, `Test: (17534, 10, 193)`). *(Not: Hazır benchmark bölünmesi dışındaki oturum/zaman sınırları, değerlendirme kapsamında ayrıca sınır koşulu olarak ele alınmıştır.)*

---

## 3. Ablasyon Çalışması ve Çıkarım Hızı Sonuçları (CPU, 15 Epoch)

Mimari bileşenlerin katkısını ölçmek amacıyla 4 farklı model aynı veri pencereleri ve hiperparametrelerle (`Adam lr=1e-3`, `batch_size=256`, `Gradient Clipping max_norm=1.0`) eğitilmiş ve test setinde `batch_size=1` ile pencere başına çıkarım süreleri ölçülmüştür:

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | F1-Score (Macro) | Çıkarım Süresi (ms/pencere) | Kapasite (pencere/sn) | Eğitim Süresi (sn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Standalone 1D-CNN | 0.6844 | 0.6517 | 0.6844 | 0.6634 | 0.3153 | 0.4422 | 2261.21 | 13.3 |
| 2. Baseline LSTM | 0.7280 | 0.6966 | 0.7280 | 0.7107 | 0.3609 | 0.4948 | 2020.82 | 15.8 |
| 3. 1D-CNN + Bi-LSTM | 0.7215 | 0.7108 | 0.7215 | 0.7128 | 0.3523 | 1.8018 | 554.99 | 43.7 |
| 4. 1D-CNN + Bi-LSTM + Attention | 0.7135 | 0.6948 | 0.7135 | 0.7035 | 0.3455 | 2.1407 | 467.13 | 52.0 |

### Ablasyon ve Hız Bulguları
* **Zamansal Modellemenin Etkisi:** Yalnızca yerel konvolüsyon kullanan `Standalone 1D-CNN` (`0.6844` Accuracy, `0.3153` Macro-F1) yerine tekrarlayan bellek eklenmesi (`LSTM` / `Bi-LSTM`), hem doğruluğu hem de Macro-F1 skorunu belirgin biçimde artırmıştır.
* **Gerçek Zamanlı Çıkarım Ölçümü:** Ana model (`1D-CNN + Bi-LSTM + Attention`), CPU üzerinde pencere başına ortalama **2.1407 ms** çıkarım süresiyle saniyede **467.13 pencere** (~4.671 paket/sn) işleyebilmektedir.

---

## 4. Sınıf Dengesizliği ve Sınıf Bazlı Performans (`1D-CNN + Bi-LSTM + Attention`)

UNSW-NB15 veri setinde *Normal* (`5610`), *Generic* (`3928`) ve *Exploits* (`3365`) sınıfları baskınken; *Worms* (`16`), *Shellcode* (`117`), *Backdoor* (`165`) ve *Analysis* (`192`) oldukça az örneğe sahiptir. Bu nedenle yalnızca genel doğruluk (`%71.35`) yerine sınıf bazlı metrikler ve `Macro-F1` (`0.3455`) birlikte raporlanmıştır:

| Sınıf | Precision | Recall | F1-Score | Test Örnek Sayısı (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **Generic** | 0.9483 | 0.9710 | 0.9595 | 3928 |
| **Normal** | 0.9128 | 0.9182 | 0.9155 | 5610 |
| **Exploits** | 0.5749 | 0.6452 | 0.6080 | 3365 |
| **Fuzzers** | 0.4046 | 0.3970 | 0.4008 | 1849 |
| **DoS** | 0.3179 | 0.3358 | 0.3266 | 1230 |
| **Reconnaissance** | 0.2399 | 0.2119 | 0.2250 | 1062 |
| **Backdoor** | 0.0476 | 0.0121 | 0.0193 | 165 |
| **Analysis** | 0.0000 | 0.0000 | 0.0000 | 192 |
| **Shellcode** | 0.0000 | 0.0000 | 0.0000 | 117 |
| **Worms** | 0.0000 | 0.0000 | 0.0000 | 16 |
| **Macro Avg** | **0.3446** | **0.3491** | **0.3455** | **17534** |
| **Weighted Avg** | **0.6948** | **0.7135** | **0.7035** | **17534** |

### Attention Yorumu ve Sınırlılıklar
* **Attention Ağırlıkları ($\alpha_{tj}$):** Modelin nihai kararının tek nedensel kanıtı olarak değil, pencere içindeki hangi zaman adımına daha yüksek ağırlık atadığını gösteren bir **odak dağılımı** olarak yorumlanmıştır.
* **Gelecek Çalışma:** Azınlık sınıflardaki düşük Macro-F1 skorunu iyileştirmek için *Class-Weighted Cross-Entropy*, *Focal Loss* veya pencere içi etiket çoğunluk oylaması yöntemleri uygulanabilir.

---

## 5. Proje Yapısı ve Kurulum

```text
bil485-cyber-ids/
├── src/
│   ├── preprocess.py          # UNSW-NB15 indirme, temizleme, ölçekleme ve pencereleme
│   ├── models.py              # 4 ablasyon modeli (1D-CNN, LSTM, CNN-BiLSTM, CNN-BiLSTM-Attention)
│   └── train.py               # Eğitim, ablasyon kıyaslaması, latency ölçümü ve grafik üretimi
├── outputs/
│   ├── best_model.pt          # Eğitilmiş ana model ağırlıkları
│   ├── model_comparison.csv   # 4 modelin metrik ve çıkarım hızı tablosu
│   ├── per_class_report.csv   # 10 sınıf için Precision, Recall, F1 raporu
│   ├── inference_benchmark.json # Pencere başına gecikme (ms) ve kapasite ölçümü
│   ├── class_distribution.png # Sınıf dağılımı grafiği
│   ├── training_curves.png    # Train / Validation Loss & Accuracy eğrileri
│   ├── confusion_matrix.png   # Hata analizi matrisi
│   └── attention_heatmap.png  # Zaman adımı attention ağırlık dağılımı
├── app.py                     # Gradio tabanlı AI-SOC canlı analiz arayüzü
├── requirements.txt           # Bağımlılıklar
└── README.md                  # Proje dokümantasyonu