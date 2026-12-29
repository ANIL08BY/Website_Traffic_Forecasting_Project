---
license: mit
tags:
  - time-series
  - forecasting
  - website-traffic
  - sarimax
  - arima
  - lstm
  - web-analytics
  - streamlit
library_name: statsmodels
---

# 🌐 Website Traffic Forecasting — Daily Website Visitors Prediction

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-website-traffic-forecasting-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Hub-yellow)](https://huggingface.co/Anl08By/Website_Traffic_Forecasting_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Website_Traffic_Forecasting_Project)

Bu projede, bir web platformunun 6 yıla yayılan **2.167 günlük ziyaretçi trafiği** (`Page.Loads`, `Unique.Visits`, `First.Time.Visits`, `Returning.Visits`) kullanılarak uçtan uca bir **Web Trafiği Zaman Serileri Analizi ve Kapasite Tahmini (Website Traffic Forecasting)** gerçekleştirilmiştir. Güçlü 7 günlük haftalık mevsimselliğe sahip seride veri temizliği, web analitiği özellik mühendisliği ve takvim dizisini koruyan aykırı değer baskılama adımları uygulanmış; **SARIMAX**, **ARIMA** ve **LSTM** modelleri karşılaştırılarak canlı **Streamlit** uygulamasına dönüştürülmüştür.

---

## 🔗 Proje Bağlantıları

* 🚀 **Canlı Streamlit Uygulaması:** [https://anil-website-traffic-forecasting-project.streamlit.app/](https://anil-website-traffic-forecasting-project.streamlit.app/)
* 🤗 **Hugging Face Model Havuzu:** [https://huggingface.co/Anl08By/Website_Traffic_Forecasting_Project/tree/main](https://huggingface.co/Anl08By/Website_Traffic_Forecasting_Project/tree/main)
* 💻 **GitHub Deposu:** [https://github.com/ANIL08BY/Website_Traffic_Forecasting_Project](https://github.com/ANIL08BY/Website_Traffic_Forecasting_Project)
* 📊 **Kaggle Veri Seti:** [Daily Website Visitors (`bobnau/daily-website-visitors`)](https://www.kaggle.com/datasets/bobnau/daily-website-visitors)

---

## 🎯 Proje Özeti ve Metodoloji

1. **Veri Temizliği ve Tip Dönüşümü:** `kagglehub` ile çekilen veri setinde modelleme değeri taşımayan `Row` sütunu çıkarılmış; binlik virgül ayracıyla metin (`string`) olarak depolanan dört ana trafik sayacı (`Page.Loads`, `Unique.Visits`, `First.Time.Visits`, `Returning.Visits`) tam sayıya dönüştürülerek kronolojik zaman dizisi oluşturulmuştur.
2. **Web Analitiği Özellik Mühendisliği (Feature Engineering):**
   * `Returning_Ratio`: Tekil ziyaretçiler içerisindeki sadık (tekrar gelen) kullanıcı oranı.
   * `Pages_Per_Visit`: Tekil ziyaret başına ortalama sayfa görüntüleme derinliği.
   * `Is_Weekend`: Cumartesi ve Pazar günlerini temsil eden hafta sonu göstergesi (`1` / `0`).
   * `MA_7`: Haftalık mevsimsel salınımı yumuşatan 7 günlük hareketli ortalama.
3. **Alan Bilgisine Uygun Aykırı Değer (Outlier) Yönetimi:**
   * Viral içerik günlerinden kaynaklanan üst uç değerleri satır silerek temizlemek Pazartesi–Pazar **7 günlük mevsimsellik fazını** kaydıracağı için hiçbir gün silinmemiştir.
   * Tüm trafik göstergelerine **1.5 * IQR Çeyreklik Baskılama (`clip`)** uygulanarak hem takvim sürekliliği korunmuş hem de tekil viral sıçramaların mevsimsel katsayıları saptırması engellenmiştir.
4. **Haftalık Ayrıştırma ve Modelleme:** `period=7` ile çarpımsal ayrıştırma ve **ADF Durağanlık Testi** sonrasında son **60 günlük** test seti üzerinde:
   * `SARIMAX(1, 1, 1)(1, 1, 1, 7)` (Haftalık mevsimsel döngü modeli)
   * `ARIMA(7, 1, 1)` (7 günlük otoregresif gecikmeli model)
   * `Sequential LSTM` (1-gün adımlı derin öğrenme modeli)
   karşılaştırılmış ve hafta içi zirve / hafta sonu düşüş ritmini faz kayması olmadan yakalayan **`SARIMAX`** en başarılı çok adımlı model olarak doğrulanmıştır.

---

## 📦 Kaydedilen Model Dosyaları (Hugging Face Hub)

Eğitilen tüm modeller [Hugging Face Model Hub](https://huggingface.co/Anl08By/Website_Traffic_Forecasting_Project/tree/main) üzerinde yayınlanmıştır:

* `sarimax_full_model.pkl`: Tüm veriyle eğitilmiş nihai `SARIMAX(1,1,1)(1,1,1,7)` canlı tahmin modeli.
* `sarimax_test_model.pkl`: Test karşılaştırması için eğitilen haftalık mevsimsel `SARIMAX` modeli.
* `arima_test_model.pkl`: Test karşılaştırması için eğitilen `ARIMA(7,1,1)` modeli.
* `minmax_scaler.pkl`: Eğitim verisi üzerinde fit edilmiş `MinMaxScaler` nesnesi.
* `lstm_model.keras`: Ertesi gün trafik tahmini üreten `Sequential LSTM` ağı.

---

## 🖥️ Streamlit Uygulaması Özellikleri

* **🔮 Dinamik Sunucu & Trafik Tahmini:** 7 ila 90 gün arasında seçilebilir ufukta günlük `SARIMAX` sayfa yükleme (`Page.Loads`) projeksiyonu ve gün bazlı kapasite tablosu.
* **🤖 LSTM Yarınki Trafik Simülatörü:** Bugünkü sayfa yükleme sayısına göre yarın beklenen trafiği anlık hesaplayan derin öğrenme aracı.
* **📊 Model Karşılaştırma Sekmesi:** 60 günlük test penceresinde `SARIMAX`, `ARIMA` ve `LSTM` modellerinin `RMSE`, `MAE`, `MAPE (%)` tablosu ve etkileşimli tahmin grafiği.
* **📅 Haftalık Mevsimsellik Analizi:** Pazartesi–Pazar günlerine göre ortalama trafik dağılımı ve sadık ziyaretçi metrikleri (`CDN` ölçeklendirme ve planlı bakım penceresi analizi).

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
# 1. Depoyu klonlayın
git clone https://github.com/ANIL08BY/Website_Traffic_Forecasting_Project.git
cd Website_Traffic_Forecasting_Project

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını başlatın
streamlit run app.py
```

---

## 📁 Depo Yapısı

```text
Website_Traffic_Forecasting_Project/
├── app.py                                              # Canlı Streamlit web uygulaması
├── Website_Traffic_Forecasting_Project_Solution.ipynb  # Uçtan uca analiz ve modelleme Notebook'u
├── requirements.txt                                    # Python bağımlılıkları
├── .gitignore                                          # Git hariç tutma kuralları
└── README.md                                           # Proje dokümantasyonu
```