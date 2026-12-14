# BIL485 — 1D-CNN + Bi-LSTM + Attention ile Ağ Trafiği Saldırı Tespiti (AI-SOC)

Bu proje, **UNSW-NB15** ağ trafiği veri seti üzerinde 10 ardışık ağ akışından oluşan zaman pencereleri (`seq_len = 10`, `193` özellik, `10` trafik sınıfı) kullanarak çok sınıflı saldırı tespiti gerçekleştiren derin öğrenme ve ablasyon çalışmasıdır.

---

## 1. Proje Katkısı ve Özgünlük

UNSW-NB15 literatürde yaygın olarak kullanılan standart bir benchmark veri setidir. Bu çalışmanın temel katkıları şunlardır:
1. **Ardışık Akış Pencereleme (`seq_len = 10`):** Tekil kayıt bazlı sınıflandırma yerine, ardışık 10 akışı pencere olarak ele alan ve nadir sınıfların kaybolmasını önlemek için penceredeki son akışın etiketini kullanan yapı.
2. **Ablasyon ve Klasik Baz Çizgisi Karşılaştırması:** `Random Forest` baz çizgisi ile `Standalone 1D-CNN`, `Baseline LSTM`, `1D-CNN + Bi-LSTM` ve `1D-CNN + Bi-LSTM + Attention` modellerinin aynı başlangıç tohumu (`SEED = 42`) ve karekök-dengeli sınıf ağırlıklarıyla karşılaştırılması.
3. **Ölçülebilir Çıkarım Hızı ve SOC Arayüzü:** Pencere başına ortalama çıkarım süresi (`ms/pencere`), sınıf bazlı Precision/Recall/F1 raporlaması ve Gradio tabanlı AI-SOC analiz arayüzü.

---

## 2. Veri Bölünmesi ve Veri Sızıntısı Önlemleri

* **Ayrı Train / Val / Test Kurgu:** `UNSW_NB15_training-set.csv` pencereleri (`8233` pencere) tabakalı (`stratified`) olarak **Train (`6998`)** ve **Validation (`1235`)** kümelerine ayrılmıştır; model seçimi (`val_macro_f1`) yalnızca Validation setine göre yapılmış, `UNSW_NB15_testing-set.csv` pencereleri (**Test: `17534`**) yalnızca en sonda tek seferlik değerlendirmede kullanılmıştır.
* **Sızıntısız Ön İşleme:** Kategorik sütunlar (`proto`, `service`, `state`) ortak sütun düzeniyle One-Hot encode edilmiş; `StandardScaler` yalnızca eğitim setine `fit` edilip doğrulama ve test setlerine `transform` uygulanmıştır. Pencereleme çakışmasız (`step = 10`) yapılmıştır. *(Not: Hazır benchmark bölünmesi dışındaki oturum/zaman sınırları, değerlendirme kapsamında ayrıca sınır koşulu olarak ele alınmıştır.)*

---

## 3. Ablasyon ve Çıkarım Hızı Sonuçları (CPU, 15 Epoch, Test Seti)

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | F1-Score (Macro) | Val Macro-F1 | Çıkarım (ms/pencere) | Kapasite (pencere/sn) | Eğitim (sn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0. Random Forest (baz çizgisi) | 0.7179 | 0.6912 | 0.7179 | 0.6651 | 0.3347 | - | - | - | 2.3 |
| 1. Standalone 1D-CNN | 0.6608 | 0.6434 | 0.6608 | 0.6474 | 0.3125 | 0.3866 | 0.5293 | 1889.31 | 7.6 |
| 2. Baseline LSTM | 0.7111 | 0.7019 | 0.7111 | 0.7053 | 0.3706 | 0.4712 | 0.6190 | 1615.57 | 10.8 |
| 3. 1D-CNN + Bi-LSTM | 0.6972 | 0.7025 | 0.6972 | 0.6989 | 0.3536 | 0.4254 | 2.1630 | 462.32 | 35.9 |
| 4. 1D-CNN + Bi-LSTM + Attention | 0.6889 | 0.7090 | 0.6889 | 0.6949 | 0.3506 | 0.4240 | 1.8262 | 547.59 | 37.9 |

### Bulgular
* Tekrarlayan bellek içeren `Baseline LSTM` (`0.3706` Macro-F1, `0.7111` Accuracy), yalnızca yerel evrişim kullanan `Standalone 1D-CNN` (`0.3125` Macro-F1) ve `Random Forest` (`0.3347` Macro-F1) modellerine kıyasla Macro-F1 açısından en yüksek değeri elde etmiştir.
* Ana model (`1D-CNN + Bi-LSTM + Attention`), CPU üzerinde pencere başına ortalama **1.8262 ms** çıkarım süresiyle saniyede **547.59 pencere** işleyebilmektedir.

---

## 4. Sınıf Dengesizliği ve Sınıf Bazlı Performans (`1D-CNN + Bi-LSTM + Attention`)

Karekök-dengeli sınıf ağırlıkları uygulanmasına rağmen *Worms* (`16`), *Shellcode* (`117`), *Backdoor* (`165`) ve *Analysis* (`192`) gibi azınlık sınıflarında test örnek sayısı oldukça düşüktür. Bu nedenle genel doğruluğun (`%68.89`) yanı sıra sınıf bazlı metrikler ve `Macro-F1` (`0.3506`) raporlanmıştır:

| Sınıf | Precision | Recall | F1-Score | Test Pencere Sayısı (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **Generic** | 0.9501 | 0.9695 | 0.9597 | 3928 |
| **Normal** | 0.9277 | 0.9036 | 0.9155 | 5610 |
| **Exploits** | 0.6599 | 0.5230 | 0.5836 | 3365 |
| **Fuzzers** | 0.3348 | 0.3294 | 0.3321 | 1849 |
| **DoS** | 0.3349 | 0.2902 | 0.3110 | 1230 |
| **Reconnaissance** | 0.2085 | 0.4284 | 0.2805 | 1062 |
| **Backdoor** | 0.0723 | 0.0727 | 0.0725 | 165 |
| **Analysis** | 0.0556 | 0.0469 | 0.0508 | 192 |
| **Shellcode** | 0.0000 | 0.0000 | 0.0000 | 117 |
| **Worms** | 0.0000 | 0.0000 | 0.0000 | 16 |
| **Macro Avg** | **0.3544** | **0.3564** | **0.3506** | **17534** |
| **Weighted Avg** | **0.7090** | **0.6889** | **0.6949** | **17534** |

### Attention Yorumu
Attention ağırlıkları ($\alpha_{tj}$), modelin kararının kesin nedensel kanıtı olarak değil; pencere içindeki zaman adımlarına verdiği **odak dağılımı** olarak yorumlanmıştır.

---

## 5. Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python src/train.py
python app.py