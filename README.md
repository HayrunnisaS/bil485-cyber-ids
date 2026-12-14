# BIL485 — 1D-CNN + Bi-LSTM + Attention ile Ağ Trafiği Saldırı Tespiti (AI-SOC)

Bu proje, **UNSW-NB15** ağ trafiği veri seti üzerinde 10 ardışık ağ akışından oluşan zaman pencereleri (`seq_len = 10`, `193` özellik, `10` trafik sınıfı) kullanarak çok sınıflı saldırı tespiti gerçekleştiren derin öğrenme ve ablasyon çalışmasıdır.

---

## 1. Proje Katkısı ve Özgünlük

UNSW-NB15 literatürde yaygın olarak kullanılan standart bir benchmark veri setidir. Bu çalışmanın katkıları şunlardır:
1. **Ardışık Akış Pencereleme (`seq_len = 10`):** Tekil kayıt bazlı sınıflandırma yerine, ardışık 10 akışı pencere olarak ele alan ve nadir sınıfların kaybolmasını önlemek için penceredeki son akışın etiketini kullanan yapı.
2. **Ablasyon ve Klasik Baz Çizgisi Karşılaştırması:** `Random Forest` baz çizgisi ile `Standalone 1D-CNN`, `Baseline LSTM`, `1D-CNN + Bi-LSTM` ve `1D-CNN + Bi-LSTM + Attention` modellerinin aynı başlangıç tohumu (`SEED = 42`) ve karekök-dengeli sınıf ağırlıklarıyla karşılaştırılması.
3. **Ölçülebilir Çıkarım Hızı ve SOC Arayüzü:** Pencere başına ortalama çıkarım süresi (`ms/pencere`), sınıf bazlı Precision/Recall/F1 raporlaması ve Gradio tabanlı AI-SOC analiz arayüzü.

---

## 2. Veri Bölünmesi, Dosya Adı Hizalama ve Veri Sızıntısı Önlemleri

* **Ters İsimlendirilmiş Dosyaların Hizalanması:** Veri kaynaklarındaki `UNSW_NB15_training-set.csv` (`82.332` satır) ve `UNSW_NB15_testing-set.csv` (`175.341` satır) dosyalarının satır sayıları kontrol edildiğinde dosya adlarının ters olduğu tespit edilmiş (`filenames_swapped: true`) ve büyük küme (`175.341` satır) Train/Val, küçük küme (`82.332` satır) Test olacak şekilde hizalanmıştır.
* **Ayrı Train / Val / Test Kurgu:** Eğitim tarafındaki pencereler (`17.534` pencere) tabakalı (`stratified`) olarak **Train (`14.903`)** ve **Validation (`2.631`)** kümelerine ayrılmıştır; model seçimi (`val_macro_f1`) yalnızca Validation setine göre yapılmış, **Test (`8.233` pencere)** kümesi yalnızca en sonda tek seferlik değerlendirmede kullanılmıştır.
* **Sızıntısız Ön İşleme:** Kategorik sütunlar (`proto`, `service`, `state`) ortak sütun düzeniyle One-Hot encode edilmiş; `StandardScaler` yalnızca eğitim setine `fit` edilip doğrulama ve test setlerine `transform` uygulanmıştır. Pencereleme çakışmasız (`step = 10`) yapılmıştır. *(Not: Hazır benchmark bölünmesi dışındaki oturum/zaman sınırları, değerlendirme kapsamında ayrıca sınır koşulu olarak ele alınmıştır.)*

---

## 3. Ablasyon ve Çıkarım Hızı Sonuçları (CPU, 15 Epoch, Test Seti)

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | F1-Score (Macro) | Val Macro-F1 | Çıkarım (ms/pencere) | Kapasite (pencere/sn) | Eğitim (sn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0. Random Forest (baz çizgisi) | 0.8304 | 0.8288 | 0.8304 | 0.8194 | 0.4059 | - | 27.2150 | 36.74 | 3.6 |
| 1. Standalone 1D-CNN | 0.7940 | 0.8117 | 0.7940 | 0.8012 | 0.3760 | 0.4106 | 1.2130 | 824.43 | 42.0 |
| 2. Baseline LSTM | 0.7871 | 0.8221 | 0.7871 | 0.8021 | 0.4055 | 0.4455 | 1.1342 | 881.71 | 36.6 |
| 3. 1D-CNN + Bi-LSTM | 0.7990 | 0.8359 | 0.7990 | 0.8128 | 0.4214 | 0.4467 | 3.2470 | 307.98 | 114.9 |
| 4. 1D-CNN + Bi-LSTM + Attention | 0.8049 | 0.8286 | 0.8049 | 0.8146 | 0.4165 | 0.4412 | 3.7597 | 265.98 | 117.2 |

### Bulgular
* Derin öğrenme modelleri arasında `1D-CNN + Bi-LSTM` (`0.4214` Macro-F1) ve ana model `1D-CNN + Bi-LSTM + Attention` (`0.4165` Macro-F1, `0.8049` Accuracy, `0.8146` Weighted F1) Macro-F1 metriklerinde `Random Forest` (`0.4059` Macro-F1) ve tekil baz çizgilerinin üzerine çıkmıştır.
* Çıkarım hızında tüm derin öğrenme modelleri CPU üzerinde pencere başına **1.13–3.76 ms** aralıktadır; ana model pencere başına **3.7597 ms** ortalama çıkarım süresiyle saniyede **265.98 pencere** işleyebilmektedir.

---

## 4. Sınıf Dengesizliği ve Sınıf Bazlı Performans (`1D-CNN + Bi-LSTM + Attention`)

Karekök-dengeli sınıf ağırlıkları uygulanmasına rağmen *Worms* (`6`), *Shellcode* (`42`), *Backdoor* (`63`) ve *Analysis* (`66`) gibi sınıflarda test pencere sayısı düşüktür. Bu nedenle genel doğruluğun (`%80.49`) yanı sıra sınıf bazlı metrikler ve `Macro-F1` (`0.4165`) raporlanmıştır:

| Sınıf | Precision | Recall | F1-Score | Test Pencere Sayısı (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 0.9902 | 0.9516 | 0.9705 | 3699 |
| **Generic** | 0.9947 | 0.8986 | 0.9442 | 1864 |
| **Exploits** | 0.6536 | 0.6341 | 0.6437 | 1104 |
| **Fuzzers** | 0.5030 | 0.6677 | 0.5738 | 620 |
| **Reconnaissance** | 0.3987 | 0.5549 | 0.4640 | 337 |
| **DoS** | 0.2990 | 0.2824 | 0.2905 | 432 |
| **Shellcode** | 0.1250 | 0.1190 | 0.1220 | 42 |
| **Worms** | 0.0909 | 0.1667 | 0.1176 | 6 |
| **Analysis** | 0.0190 | 0.0303 | 0.0234 | 66 |
| **Backdoor** | 0.0149 | 0.0159 | 0.0154 | 63 |
| **Macro Avg** | **0.4089** | **0.4321** | **0.4165** | **8233** |
| **Weighted Avg** | **0.8286** | **0.8049** | **0.8146** | **8233** |

### Attention Yorumu
Attention ağırlıkları ($\alpha_{tj}$), modelin kararının kesin nedensel kanıtı olarak değil; pencere içindeki zaman adımlarına verdiği **odak dağılımı** olarak yorumlanmıştır.

---

## 5. Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python src/train.py
python app.py