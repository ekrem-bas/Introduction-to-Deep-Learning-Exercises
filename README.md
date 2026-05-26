# Derin Öğrenme Modelleri Karşılaştırmalı Analiz Projesi

Bu proje; Yapay Sinir Ağları (**ANN**), Evrişimli Sinir Ağları (**CNN**) ve Yinelemeli Sinir Ağları (**RNN-LSTM**) mimarilerinin farklı veri tipleri (Tabüler Veri, Görsel Veri ve Zaman Serisi Verisi) üzerindeki performanslarını, mimari tasarımlarını ve eğitim süreçlerini analiz eden kapsamlı bir derin öğrenme çalışmasıdır.

Proje kapsamında geliştirilen üç temel modelin analizi, veri ön işleme adımları, katman yapıları, hiperparametreleri ve eğitim sonuçları aşağıda detaylandırılmıştır.

---

## 🚀 Proje Mimarisine Genel Bakış

| Model Dosyası | Veri Türü | Problem Tipi | Kullanılan Mimari | Temel Metrikler |
| :--- | :--- | :--- | :--- | :--- |
| **`ann.ipynb`** | Tabüler (Müşteri Kredi Verisi) | İkili Sınıflandırma (*Binary Classification*) | Multi-Layer Perceptron (5 Katmanlı ANN) | **Doğruluk (Accuracy):** %91 <br> **F1-Skor:** %87 (Macro Avg) |
| **`cnn.ipynb`** | Görsel (6 Sınıflı Nesne Seti) | Çoklu Sınıflandırma (*Multi-class Classification*) | 4 Bloklu Özel CNN (Conv2D + BatchNorm + Dropout) | **Doğruluk (Accuracy):** %76.74 <br> **ROC-AUC:** 0.9528 |
| **`rnn.ipynb`** | Zaman Serisi (Bitcoin Fiyatı) | Regresyon (*Time-Series Forecasting*) | 2 Katmanlı LSTM (Long Short-Term Memory) | **MAE:** 0.0357 <br> **R² Skoru:** 0.7620 |

---

## 📊 1. Yapay Sinir Ağları (ANN) - Kredi Onay Durumu Tahmini (`ann.ipynb`)

### 📂 Veri Seti ve Ön İşleme
*   **Veri Seti (`loan_data.csv`):** 45,000 satır ve 14 sütundan oluşan tabüler bir veri setidir. Bireylerin yaş, gelir, eğitim durumu, iş deneyimi, ev sahipliği, kredi miktarı, kredi faiz oranı ve geçmiş kredi gecikme geçmişi gibi özelliklerini içerir. Hedef değişken `loan_status` (0: Onaylanmadı, 1: Onaylandı) şeklindedir.
*   **Veri Analizi ve Temizliği:**
    *   `df.duplicated().any()` kontrolü yapılarak yinelenen satır olmadığı doğrulanmıştır.
    *   Eksik değer (`null`) kontrolü yapılmış ve veri setinde eksik veri bulunmadığı saptanmıştır.
*   **Kategorik Değişkenlerin Dönüştürülmesi (Encoding):**
    *   **Label Encoding:** Eğitim durumu (`person_education`) sütununa hiyerarşik önem derecesine göre manuel dönüşüm uygulanmıştır (`High School: 0`, `Associate: 1`, `Bachelor: 2`, `Master: 3`, `Doctorate: 4`). Geçmiş borç bilgisi (`previous_loan_defaults_on_file`) sütunu da `LabelEncoder` ile ikili duruma getirilmiştir.
    *   **One-Hot Encoding:** Kategorik yapıdaki cinsiyet (`person_gender`), ev sahipliği (`person_home_ownership`) ve kredi kullanım amacı (`loan_intent`) özellikleri `pd.get_dummies(..., drop_first=True)` fonksiyonu ile sayısal vektörlere dönüştürülmüştür.
*   **Özellik Ölçeklendirme (Feature Scaling):**
    *   Sayısal sütunlar (`person_age`, `person_income`, `person_emp_exp`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`, `credit_score`) verilerin gradyan inişi (Gradient Descent) sırasında dengeli öğrenmesi amacıyla `StandardScaler` ile normalize edilmiştir.
*   **Eğitime Hazırlık:** Veri seti %80 Eğitim ve %20 Test olarak bölünmüş (`train_test_split`), ardından PyTorch Tensörlerine (`torch.float32`) dönüştürülmüştür.

### 🧠 Model Tasarımı
Model, aşırı öğrenmeyi (*overfitting*) engellemek amacıyla Dropout katmanlarıyla desteklenmiş **5 katmanlı derin bir yapay sinir ağıdır (MLP)**:

```python
ANNModel(
  (fc1): Linear(in_features=19, out_features=256) -> ReLU() -> Dropout(p=0.2)
  (fc2): Linear(in_features=256, out_features=128) -> ReLU() -> Dropout(p=0.2)
  (fc3): Linear(in_features=128, out_features=64) -> ReLU() -> Dropout(p=0.2)
  (fc4): Linear(in_features=64, out_features=32) -> ReLU() -> Dropout(p=0.2)
  (fc5): Linear(in_features=32, out_features=2) (Sınıf olasılıkları için çıkış)
)
```

### ⚙️ Eğitim Süreci ve Hiperparametreler
*   **Epoch Sayısı:** 100
*   **Öğrenme Oranı (Learning Rate):** 0.001
*   **Optimizasyon Algoritması:** Adam Optimizer
*   **Kayıp Fonksiyonu:** `CrossEntropyLoss` (Çok sınıflı/İkili sınıflandırma için)
*   **Eğitim Süresi:** 11.05 saniye (CPU üzerinde hızlı yakınsama sağlanmıştır).

### 📈 Eğitim Sonuçları ve Yorumlama
Eğitim süresince her 10 epoch'ta bir kaydedilen kayıp (loss) değerleri:
*   **Epoch 10:** Train Loss: 0.52893 | Test Loss: 0.51620
*   **Epoch 50:** Train Loss: 0.25008 | Test Loss: 0.22787
*   **Epoch 100:** Train Loss: 0.20865 | Test Loss: 0.20317

#### Test Verisi Sınıflandırma Raporu:
*   **Genel Doğruluk (Accuracy):** **%91**
*   **No (Kredi Onaylanmadı - Sınıf 0):** Precision: %93, Recall: %95, F1-Score: %94
*   **Yes (Kredi Onaylandı - Sınıf 1):** Precision: %82, Recall: %77, F1-Score: %79

> [!NOTE]
> **Yorum:** Model, kredi onaylanmayan durumları tahmin etmede son derece başarılıdır (%95 duyarlılık). Kredi onaylanan ("Yes") sınıfındaki görece düşük recall (%77) ve F1-skor (%79) değeri, veri setindeki sınıf dengesizliğinden (imbalance) kaynaklanmaktadır (No desteği: 6990, Yes desteği: 2010). Buna rağmen, %91'lik genel doğruluk oranı tabüler bir finansal tahmin modeli için oldukça güçlü bir başarıya işaret etmektedir.

---

## 📷 2. Evrişimli Sinir Ağları (CNN) - Çok Sınıflı Görsel Sınıflandırma (`cnn.ipynb`)

### 📂 Veri Seti ve Ön İşleme
*   **Veri Seti:** 6 farklı dengeli sınıftan (`cardboard`, `clothes`, `glass`, `paper`, `plastic`, `shoes`) oluşan bir görsel veri setidir.
    *   **Toplam Eğitim Görseli:** 5,760
    *   **Toplam Test Görseli:** 1,440
*   **Veri Ön İşleme (Data Transforms):**
    *   Görseller `128x128` piksel boyutuna yeniden boyutlandırılmıştır (`transforms.Resize((128, 128))`).
    *   Piksel değerleri PyTorch tensörlerine dönüştürülmüş ve Imagenet standartlarında normalize edilmiştir:
        `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
    *   Modelin genelleştirme yeteneğini artırmak amacıyla eğitim setine veri artırımı (*data augmentation*) uygulanmıştır.

### 🧠 Model Tasarımı
Öznitelik çıkarımı (Feature Extraction) için **4 adet Evrişimli (Convolutional) Blok** ve sınıflandırma (Classification) için **2 adet Tam Bağlantılı (Fully Connected) Katman** içeren özel bir CNN mimarisi tasarlanmıştır:

```mermaid
graph TD
    Input["Giriş Görseli (128x128x3)"] --> Block1["Blok 1: Conv2D (32 kanal, 3x3) -> BatchNorm -> ReLU -> MaxPool -> Dropout2D (0.1)"]
    Block1 --> Block2["Blok 2: Conv2D (64 kanal, 3x3) -> BatchNorm -> ReLU -> MaxPool -> Dropout2D (0.1)"]
    Block2 --> Block3["Blok 3: Conv2D (128 kanal, 3x3) -> BatchNorm -> ReLU -> MaxPool -> Dropout2D (0.15)"]
    Block3 --> Block4["Blok 4: Conv2D (256 kanal, 3x3) -> BatchNorm -> ReLU -> MaxPool -> Dropout2D (0.2)"]
    Block4 --> Flatten["Düzleştirme (Flatten): 256 x 8 x 8 = 16,384 Özellik"]
    Flatten --> FC1["FC Katmanı 1: Linear (16384 -> 128) -> ReLU -> Dropout (0.3)"]
    FC1 --> Output["Çıkış Katmanı: Linear (128 -> 6 Sınıf)"]
```

### ⚙️ Eğitim Süreci ve Hiperparametreler
*   **Eğitim Cihazı:** Apple Silicon GPU ivmelendirmesi (`mps` device) kullanılarak yüksek hızda eğitim gerçekleştirilmiştir.
*   **Epoch Sayısı:** 50
*   **Öğrenme Oranı (Learning Rate):** 0.002
*   **Kayıp Fonksiyonu:** `CrossEntropyLoss`
*   **Optimizasyon Algoritması:** Adam (Aşırı öğrenmeyi engellemek için `weight_decay=1e-4` L2 regülasyonu eklenmiştir).
*   **Toplam Eğitim Süresi:** 1357.73 saniye (Yaklaşık 22.6 dakika).

### 📈 Eğitim Sonuçları ve Yorumlama
Eğitim süresince elde edilen önemli adımlar:
*   **Epoch 1:** Train Loss: 1.8907, Train Acc: %30.40 | Test Loss: 1.4191, Test Acc: %40.83
*   **Epoch 25:** Train Loss: 0.6976, Train Acc: %74.55 | Test Loss: 0.8242, Test Acc: %72.85
*   **Epoch 50:** Train Loss: 0.3369, Train Acc: %87.01 | Test Loss: 0.7995, Test Acc: **%76.74**

#### Test Verisi Performans Raporu:
*   **Genel Doğruluk (Accuracy):** **%77 (0.7674)**
*   **F1-Skor (Ağırlıklı Ortalama):** **0.7651**
*   **ROC-AUC Skoru:** **0.9528** (Sınıfların ayırt edilebilirliğinde mükemmel seviye)

#### Sınıf Bazlı F1-Skor Analizi:
1.  **Clothes (Kıyafetler):** %83 (En yüksek başarı)
2.  **Shoes (Ayakkabılar):** %80
3.  **Cardboard (Karton):** %79
4.  **Paper (Kağıt):** %76
5.  **Glass (Cam):** %74
6.  **Plastic (Plastik):** %68 (En düşük başarı)

> [!TIP]
> **Yorum:** Kıyafet (`clothes`) ve ayakkabı (`shoes`) sınıfları belirgin şekilsel sınırları ve dokusal özellikleri nedeniyle model tarafından yüksek doğrulukla ayırt edilmektedir. Plastik (`plastic`) ve cam (`glass`) nesnelerin F1-skorlarının düşük olması, bu malzemelerin şeffaflık, yansıma ve diğer sınıflara (özellikle cam ve plastik şişelerin şekilsel benzerliği) benzemelerinden kaynaklanan zorlukları göstermektedir. Ayrıca, 50 epoch sonunda Train Accuracy %87 iken Test Accuracy'nin %76.74 olması hafif bir overfitting (aşırı öğrenme) eğilimini gösterir. İlerleyen çalışmalarda veri artırımı (data augmentation) teknikleri yoğunlaştırılarak bu durum düzeltilebilir.

---

## 📈 3. Yinelemeli Sinir Ağları (RNN) - Bitcoin Fiyat Tahmini (`rnn.ipynb`)

### 📂 Veri Seti ve Ön İşleme
*   **Veri Seti (`portfolio_data.csv`):** Farklı finansal varlıkların tarihsel fiyat verilerini içerir. Bu projede sadece `Date` ve `BTC` (Bitcoin) fiyat verileri (1520 satır) filtrelenerek regresyon problemi olarak ele alınmıştır.
*   **Veri Ön İşleme:**
    *   `df.isna().sum()` ile eksik veri olmadığı, `df.duplicated().sum() -> 0` ile de çoklanan satır bulunmadığı gözlemlenmiştir.
    *   **Normalizasyon:** Bitcoin fiyatları, LSTM modelinin gradyan patlamalarını engellemek amacıyla `MinMaxScaler` ile `[0, 1]` aralığına sıkıştırılmıştır.
    *   **Zaman Serisi Bölünmesi:** Zaman serilerinin yapısı gereği verilerin sırası korunmalı ve rastgele karıştırma (shuffling) yapılmamalıdır. Bu nedenle, veriler `shuffle=False` parametresi ile ilk %80'i eğitim, son %20'si test olacak şekilde kronolojik olarak bölünmüştür.
    *   **Kayan Pencere (Sliding Window):** Modelin geçmiş 10 günlük fiyat verisine bakarak (`window_size = 10`) 11. gündeki fiyatı tahmin etmesi sağlanmıştır. Bu sayede veriler `[Batch_Size, Window_Size, Features]` biçiminde 3 boyutlu tensör haline getirilmiştir:
        *   `X_train` Boyutu: `(1206, 10, 1)` | `y_train` Boyutu: `(1206, 1)`
        *   `X_test` Boyutu: `(294, 10, 1)`  | `y_test` Boyutu: `(294, 1)`

### 🧠 Model Tasarımı
Zaman serilerindeki uzun vadeli bağımlılıkları yakalayabilen 2 katmanlı bir **LSTM (Long Short-Term Memory)** mimarisi ve çıkış katmanı olarak doğrusal bir tam bağlantılı katman tasarlanmıştır:

```python
LSTMRNN(
  (lstm): LSTM(input_size=1, hidden_size=64, num_layers=2, batch_first=True)
  (fc): Linear(in_features=64, out_features=1) (Tahmin edilen fiyat değeri)
)
```

### ⚙️ Eğitim Süreci ve Hiperparametreler
*   **Epoch Sayısı:** 100
*   **Öğrenme Oranı (Learning Rate):** 0.001
*   **Kayıp Fonksiyonu:** `MSELoss` (Mean Squared Error - Regresyon standartı)
*   **Optimizasyon Algoritması:** Adam Optimizer
*   **Eğitim Süresi:** 4.13 saniye (Çok hızlı bir şekilde kararlı duruma ulaşmıştır).

### 📈 Eğitim Sonuçları ve Yorumlama
Eğitim adımlarındaki MSE kaybı değişimi:
*   **Epoch 10:** Train Loss: 0.02285 | Test Loss: 0.06271
*   **Epoch 30:** Train Loss: 0.00310 | Test Loss: 0.00217
*   **Epoch 50:** Train Loss: 0.00109 | Test Loss: 0.00100
*   **Epoch 100:** Train Loss: 0.00073 | Test Loss: 0.00196

#### Regresyon Değerlendirme Metrikleri:
*   **Ortalama Mutlak Hata (MAE):** **0.03570** (Normalize edilmiş fiyat ölçeğinde)
*   **Belirleme Katsayısı ($R^2$ Skoru):** **%76.20 (0.7620)**

> [!IMPORTANT]
> **Yorum:** Test verilerinde elde edilen %76.20'lik $R^2$ skoru, tasarlanan LSTM modelinin Bitcoin gibi yüksek volatiliteye sahip finansal varlıkların fiyat yönelimini ve trendini başarılı bir şekilde takip edebildiğini gösterir. Eğitim ve test kayıplarının (MSE) her ikisinin de sıfıra çok yakın değerlere kararlı bir şekilde inmesi, modelin kararlı çalıştığını kanıtlar. Ancak regresyon tahminlerinde hata birikimi riski göz önünde bulundurularak, uzun vadeli tahminler yerine kısa vadeli (1 günlük) tahminler için kullanılması tavsiye edilmektedir.

---

## 🛠️ Nasıl Çalıştırılır?

### 1. Gereksinimlerin Yüklenmesi
Bu projeyi kendi yerel ortamınızda çalıştırmak için aşağıdaki kütüphanelerin yüklü olması gerekmektedir. Python 3.8+ ortamında aşağıdaki komutla yükleme yapabilirsiniz:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 2. Proje Dosyalarının Çalıştırılması
Jupyter Lab veya Jupyter Notebook arayüzünü başlatarak ilgili dosyaları sırasıyla çalıştırabilirsiniz:

```bash
jupyter notebook
```

*   **Tabüler Analiz için:** `ann.ipynb`
*   **Görsel Sınıflandırma için:** `cnn.ipynb`
*   **Zaman Serisi Tahmini için:** `rnn.ipynb` dosyalarını açıp tüm hücreleri sırayla çalıştırabilirsiniz.
