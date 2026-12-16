# HearForMe | Yapay Zekâ Destekli Çevresel Ses Asistanı

> Derin öğrenme tabanlı çevresel ses sınıflandırma, kritik ses tespiti ve öncelik temelli görsel bildirim sistemi.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

![Accuracy](https://img.shields.io/badge/Test_Accuracy-96.50%25-2EA44F)
![Macro F1](https://img.shields.io/badge/Macro_F1-96.46%25-2EA44F)
![Classes](https://img.shields.io/badge/Sound_Classes-50-blue)
![Dataset](https://img.shields.io/badge/Dataset-ESC--50-orange)
![Status](https://img.shields.io/badge/Status-Academic_Prototype-lightgrey)

## İçindekiler

- [Proje Hakkında](#proje-hakkında)
- [Problem Tanımı](#problem-tanımı)
- [Projenin Özgün Değeri](#projenin-özgün-değeri)
- [Sistem Mimarisi](#sistem-mimarisi)
- [Veri Seti](#veri-seti)
- [Veri Ön İşleme](#veri-ön-işleme)
- [Derin Öğrenme Modelleri](#derin-öğrenme-modelleri)
- [Deneysel Metodoloji](#deneysel-metodoloji)
- [Performans Sonuçları](#performans-sonuçları)
- [Gerçek Ortam Testleri](#gerçek-ortam-testleri)
- [Görsel Bildirim Mekanizması](#görsel-bildirim-mekanizması)
- [Kullanıcı Arayüzü](#kullanıcı-arayüzü)
- [Kullanılan Teknolojiler](#kullanılan-teknolojiler)
- [Proje Klasör Yapısı](#proje-klasör-yapısı)
- [Büyük Dosyalar ve Model Ağırlıkları](#büyük-dosyalar-ve-model-ağırlıkları)
- [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)
- [Proje Ekibi ve Bireysel Katkılar](#proje-ekibi-ve-bireysel-katkılar)
- [Teknik Dokümantasyon](#teknik-dokümantasyon)
- [Sınırlılıklar](#sınırlılıklar)
- [Gelecek Çalışmalar](#gelecek-çalışmalar)
- [Kaynakça](#kaynakça)

---

## Proje Hakkında

HearForMe, işitme engelli ve işitme güçlüğü yaşayan bireylerin çevrelerinde meydana gelen sesleri fark edebilmelerini desteklemek amacıyla geliştirilen yapay zekâ tabanlı bir çevresel ses asistanıdır.

Sistem, çevresel sesleri derin öğrenme modelleri aracılığıyla analiz etmekte, 50 farklı ses kategorisi arasından sınıflandırma gerçekleştirmekte ve algılanan sesin önem derecesine göre görsel bildirimler üretmektedir.

Proje kapsamında geleneksel CNN tabanlı yaklaşımlar ile önceden eğitilmiş Transformer tabanlı ses modelleri karşılaştırılmıştır. Model seçiminde yalnızca sınıflandırma doğruluğu değil; genelleme performansı, kritik ses tespit başarısı, yanlış alarm oranı, tahmin güven skoru ve hesaplama maliyeti de değerlendirilmiştir.

En başarılı model olarak belirlenen BEATs, geliştirilen bildirim karar mekanizması ve Gradio kullanıcı arayüzü ile bütünleştirilerek uçtan uca çalışan bir akademik prototipe dönüştürülmüştür.

## Problem Tanımı

Çevresel sesler, insanların günlük yaşamlarında çevreleriyle etkileşim kurmalarında ve potansiyel tehlikeleri fark etmelerinde önemli bir rol oynamaktadır.

İşitme engelli bireyler açısından aşağıdaki seslerin fark edilememesi çeşitli erişilebilirlik ve güvenlik sorunlarına neden olabilmektedir:

- Acil durum sirenleri
- Araç kornaları
- Yangın ve saat alarmları
- Cam kırılması
- Bebek ağlaması
- Kapı tıklaması
- Çevrede meydana gelen diğer önemli sesler

Geleneksel ses sınıflandırma sistemleri genellikle algılanan sesin kategorisini belirlemeye odaklanmaktadır. Ancak erişilebilirlik odaklı uygulamalarda sesin türünün yanında kullanıcı açısından taşıdığı önem de değerlendirilmelidir.

HearForMe bu problemi ses sınıflandırma, güven skoru analizi ve öncelik tabanlı bildirim mekanizmasını bir araya getirerek ele almaktadır.

## Projenin Özgün Değeri

HearForMe yalnızca bir ses sınıflandırma modeli değil, model tahminlerini kullanıcı açısından anlamlı bildirimlere dönüştüren bir erişilebilirlik prototipidir.

Projenin temel katkıları:

- Üç farklı derin öğrenme mimarisinin dört deneysel yaklaşım üzerinden karşılaştırılması.
- Gain Augmentation yönteminin CNN performansı üzerindeki etkisinin araştırılması.
- AST ve BEATs modellerinin transfer öğrenme ile ESC-50 veri setine uyarlanması.
- Kısmi ince ayar (Partial Fine-Tuning) stratejisinin uygulanması.
- Kontrollü veri seti ve gerçek ortam performanslarının ayrı değerlendirilmesi.
- Kritik ses tespiti ve yanlış alarm analizlerinin gerçekleştirilmesi.
- 50 ses kategorisinin üç bildirim önceliğine ayrılması.
- Düşük güvenli kritik sesler için ayrı uyarı mekanizması oluşturulması.
- Türkçe, renkli, simgeli ve açıklayıcı görsel bildirimlerin sunulması.
- Modelin etkileşimli kullanıcı arayüzüne entegre edilmesi.

## Sistem Mimarisi

```mermaid
flowchart TD
    A[Ses Girdisi] --> B[Ses Ön İşleme]
    B --> C[16 kHz Standart Ses Verisi]
    C --> D[Özellik Çıkarımı]
    D --> E[BEATs Modeli]
    E --> F[50 Sınıflı Tahmin]
    F --> G[Softmax Güven Skoru]
    G --> H[Bildirim Karar Mekanizması]
    H --> I[P1 Kritik]
    H --> J[P2 Dikkat]
    H --> K[P3 Bilgi]
    I --> L[Gradio Kullanıcı Arayüzü]
    J --> L
    K --> L
```

### Sistem Katmanları

| Katman | Görev |
|---|---|
| Veri giriş katmanı | Mikrofon kaydı veya ses dosyası yükleme |
| Ön işleme katmanı | Ses verisinin model giriş formatına dönüştürülmesi |
| Özellik çıkarım katmanı | Akustik özelliklerin elde edilmesi |
| Derin öğrenme katmanı | Çevresel ses sınıflandırması |
| Karar katmanı | Tahmin güveni ve bildirim önceliğinin değerlendirilmesi |
| Sunum katmanı | Türkçe görsel bildirimlerin kullanıcıya sunulması |

## Veri Seti

Projede çevresel ses sınıflandırma araştırmalarında yaygın olarak kullanılan ESC-50 veri setinden yararlanılmıştır.

ESC-50, günlük yaşamda karşılaşılabilecek çevresel seslerden oluşan dengeli bir ses sınıflandırma veri setidir.

| Özellik | Değer |
|---|---|
| Veri seti | ESC-50 |
| Toplam kayıt sayısı | 2.000 |
| Toplam sınıf sayısı | 50 |
| Sınıf başına kayıt | 40 |
| Kayıt süresi | 5 saniye |
| Fold sayısı | 5 |
| Hedef örnekleme frekansı | 16.000 Hz |
| Mel bant sayısı | 128 |

### Ana Ses Kategorileri

| Kategori | Örnek Sesler |
|---|---|
| Hayvan sesleri | Köpek, kedi, kuş |
| Doğal çevre sesleri | Yağmur, rüzgâr, gök gürültüsü |
| İnsan sesleri | Bebek ağlaması, öksürme, alkış |
| Ev içi sesler | Kapı tıklaması, alarm, cam kırılması |
| Dış ortam sesleri | Siren, korna, tren, uçak |

Orijinal veri seti: [ESC-50 GitHub Repository](https://github.com/karolpiczak/ESC-50)

### Veri Bölümlendirme

ESC-50 veri setinin mevcut fold yapısı kullanılarak eğitim, doğrulama ve test kümeleri oluşturulmuştur.

| Veri Kümesi | Fold | Örnek Sayısı | Oran |
|---|---|---:|---:|
| Eğitim | 1, 2, 3 | 1.200 | %60 |
| Doğrulama | 4 | 400 | %20 |
| Test | 5 | 400 | %20 |

Veri bölümlendirmesi, modellerin karşılaştırılabilir koşullar altında değerlendirilmesi amacıyla kullanılmıştır.

## Veri Ön İşleme

Ham ses kayıtlarının model eğitimine uygun hale getirilmesi için çeşitli ön işleme ve özellik çıkarım işlemleri gerçekleştirilmiştir.

### Keşifsel Veri Analizi

- Sınıf dağılımlarının incelenmesi.
- Metadata analizi.
- Ses kayıtlarının süre ve örnekleme özelliklerinin değerlendirilmesi.
- Dalga formu görselleştirmeleri.
- Mel spektrogram görselleştirmeleri.
- Sessizlik oranlarının incelenmesi.
- Fold ve kaynak dosya örtüşmelerinin araştırılması.

### Ses Standardizasyonu

| Parametre | Değer |
|---|---:|
| Örnekleme frekansı | 16.000 Hz |
| Hedef ses süresi | 5 saniye |
| FFT boyutu | 1.024 |
| Hop Length | 320 |
| Mel bant sayısı | 128 |
| Minimum frekans | 20 Hz |
| Maksimum frekans | 8.000 Hz |
| Random Seed | 42 |

### Log-Mel Spektrogram

Ses sinyallerinin zaman ve frekans özelliklerini temsil etmek amacıyla Log-Mel spektrogramları oluşturulmuştur.

CNN tabanlı modeller, bu iki boyutlu akustik temsiller üzerinden ses sınıflandırması gerçekleştirmektedir.

### Normalizasyon

Normalizasyon istatistikleri eğitim kümesinden hesaplanmıştır.

Bu yaklaşım, doğrulama ve test verilerinden elde edilen istatistiklerin eğitim sürecine aktarılmasını önlemek amacıyla tercih edilmiştir.

### Gain Augmentation

Ses sinyallerinin genlik seviyeleri değiştirilerek farklı ses şiddetlerine karşı model dayanıklılığının artırılması araştırılmıştır.

Gain Augmentation uygulanan CNN modeli, temel CNN modeliyle karşılaştırılarak veri artırmanın sınıflandırma ve gerçek ortam performansına etkisi değerlendirilmiştir.

## Derin Öğrenme Modelleri

Proje kapsamında üç farklı mimari ve dört deneysel yaklaşım değerlendirilmiştir.

### 1. Baseline CNN

Log-Mel spektrogramlarından akustik özelliklerin öğrenilmesi amacıyla evrişimli sinir ağı tabanlı bir sınıflandırma modeli geliştirilmiştir.

Bu model, daha gelişmiş mimarilerin performansını değerlendirmek için referans model olarak kullanılmıştır.

Temel özellikleri:

- Spektrogram tabanlı giriş
- Evrişimli özellik çıkarımı
- 50 sınıflı sınıflandırma
- Eğitim ve doğrulama eğrilerinin analizi
- Confusion Matrix ve sınıf bazlı F1 değerlendirmesi

### 2. CNN + Gain Augmentation

Baseline CNN mimarisi korunarak eğitim verilerine genlik tabanlı veri artırma uygulanmıştır.

Bu deney ile model mimarisi değiştirilmeden veri artırmanın performansa katkısı araştırılmıştır.

### 3. Audio Spectrogram Transformer (AST)

AST, ses spektrogramlarını Transformer mimarisi aracılığıyla işleyen bir derin öğrenme modelidir.

Projede AudioSet üzerinde önceden eğitilmiş model ağırlıklarından yararlanılarak ESC-50 sınıflandırma görevine transfer öğrenme uygulanmıştır.

#### Partial Fine-Tuning Stratejisi

- Modelin başlangıçta tüm parametreleri dondurulmuştur.
- Son dört Transformer katmanı eğitime açılmıştır.
- Son normalizasyon katmanı eğitime açılmıştır.
- Sınıflandırma katmanı 50 ses kategorisine uyarlanmıştır.
- Model parametrelerinin yaklaşık %32,93'ü eğitilmiştir.

#### AST Eğitim Yapılandırması

| Hiperparametre | Değer |
|---|---|
| Maksimum epoch | 30 |
| Backbone Learning Rate | 0.00001 |
| Classifier Learning Rate | 0.0001 |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss |
| Label Smoothing | 0.1 |
| Weight Decay | 0.01 |
| Early Stopping Patience | 7 |
| Gradient Clipping | 1.0 |
| Scheduler | CosineAnnealingLR |
| Mixed Precision | CUDA ortamında aktif |

Backbone ve sınıflandırma katmanı için farklı öğrenme oranları kullanılarak önceden öğrenilmiş akustik temsillerin korunması ve yeni sınıflandırma görevinin öğrenilmesi amaçlanmıştır.

### 4. BEATs

BEATs (Audio Pre-Training with Acoustic Tokenizers), önceden öğrenilmiş akustik temsillerden yararlanan Transformer tabanlı bir ses modelidir.

Proje kapsamında BEATs mimarisi ESC-50 veri setindeki 50 ses sınıfına uyarlanmıştır.

Gerçekleştirilen çalışmalar:

- Önceden eğitilmiş checkpoint dosyasının entegrasyonu.
- Model mimarisinin ve özellik çıkarım mekanizmasının incelenmesi.
- ESC-50 için sınıflandırma katmanının oluşturulması.
- Kısmi ince ayar stratejisinin uygulanması.
- Model giriş ve çıkış boyutlarının doğrulanması.
- Forward ve Backward kontrolleri.
- Eğitim hiperparametrelerinin belirlenmesi.
- Eğitim ve doğrulama performansının izlenmesi.
- Test ve gerçek ortam performanslarının değerlendirilmesi.

BEATs, deneysel sonuçlar doğrultusunda HearForMe uygulamasının nihai sınıflandırma modeli olarak seçilmiştir.

## Deneysel Metodoloji

Model performansları yalnızca genel doğruluk üzerinden değerlendirilmemiştir.

Aşağıdaki analizler gerçekleştirilmiştir:

| Değerlendirme | Amaç |
|---|---|
| Accuracy | Genel sınıflandırma başarısı |
| Precision | Pozitif tahminlerin doğruluğu |
| Recall | Gerçek sınıfların tespit başarısı |
| Macro F1 | Sınıflar arasında dengeli performans değerlendirmesi |
| Top-3 Accuracy | Gerçek sınıfın ilk üç tahmin içerisinde bulunması |
| Confusion Matrix | Birbirine karıştırılan ses sınıflarının incelenmesi |
| Learning Curves | Eğitim ve doğrulama davranışlarının analizi |
| Confidence Analysis | Doğru ve yanlış tahminlerin güven skorlarının incelenmesi |
| Data Leakage Analysis | Veri kümeleri arasındaki olası örtüşmelerin araştırılması |
| Critical Sound Detection | Kritik seslerin algılanma başarısı |
| False Alarm Analysis | Yanlış kritik ses bildirimlerinin incelenmesi |
| Inference Time | Model çıkarım maliyetinin değerlendirilmesi |
| Model Size | Depolama ve dağıtım maliyetinin değerlendirilmesi |

## Performans Sonuçları

### ESC-50 Test Kümesi

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline CNN | %70,25 | %68,35 |
| CNN + Gain Augmentation | %72,50 | %70,08 |
| AST | %93,25 | %93,15 |
| **BEATs** | **%96,50** | **%96,46** |

### Doğruluk Karşılaştırması

```text
Baseline CNN          ██████████████░░░░░░  %70,25
CNN + Gain            ███████████████░░░░░  %72,50
AST                   ███████████████████░  %93,25
BEATs                 ███████████████████░  %96,50
```

### Performans Farkları

| Karşılaştırma | Doğruluk Artışı |
|---|---:|
| CNN + Gain / Baseline CNN | +2,25 yüzde puan |
| AST / Baseline CNN | +23,00 yüzde puan |
| BEATs / Baseline CNN | +26,25 yüzde puan |
| BEATs / AST | +3,25 yüzde puan |

### Nihai Model: BEATs

| Metrik | Sonuç |
|---|---:|
| Test Accuracy | %96,50 |
| Macro F1 | %96,46 |
| Top-3 Accuracy | %99,75 |

400 örnekten oluşan test kümesinde BEATs modeli 386 örneği doğru sınıflandırmıştır.

### Sonuçların Değerlendirilmesi

Gain Augmentation, CNN modelinin ESC-50 test performansında iyileşme sağlamıştır. Bununla birlikte mevcut gerçek ortam testlerinde aynı düzeyde bir iyileşme gözlemlenmemiştir.

Transformer tabanlı modeller, önceden öğrenilmiş akustik temsillerden yararlanarak CNN tabanlı yaklaşımlardan daha yüksek sınıflandırma performansı göstermiştir.

BEATs modeli, sınıflandırma başarısı ve gerçek ortam test sonuçları doğrultusunda nihai uygulama için tercih edilmiştir.

Deneysel sonuçlara ilişkin ayrıntılı grafikler ve analiz dosyaları [results](./results/) klasöründe bulunmaktadır.

## Gerçek Ortam Testleri

Modellerin kontrollü veri seti dışındaki davranışlarını incelemek amacıyla gerçek ortam ses kayıtları üzerinde ek değerlendirmeler gerçekleştirilmiştir.

Bu değerlendirmelerde genel sınıflandırma başarısının yanında kritik seslerin algılanması ve yanlış alarm davranışları da araştırılmıştır.

| Model | Etiketli Örneklerde Doğruluk |
|---|---:|
| Baseline CNN | 8/16 — %50 |
| CNN + Gain Augmentation | 8/16 — %50 |
| AST | 15/16 — %93,75 |
| **BEATs** | **16/16 — %100** |

### BEATs Kritik Ses Performansı

- Kritik ses tespiti: 11/11
- Etiketli örneklerde doğru sınıflandırma: 16/16

Bu sonuçlar sınırlı sayıdaki gerçek ortam kaydına dayanmaktadır. Modelin tüm gerçek yaşam koşullarında aynı performansı göstereceği anlamına gelmemektedir.

## Görsel Bildirim Mekanizması

HearForMe'nin uygulama katmanında model tahminleri, sesin önem derecesi ve güven skoru kullanılarak görsel bildirimlere dönüştürülmektedir.

### Bildirim Öncelikleri

50 ses kategorisi üç farklı öncelik grubuna ayrılmıştır.

| Öncelik | Kategori | Sınıf Sayısı | Renk |
|---|---|---:|---|
| P1 | Kritik | 5 | Kırmızı |
| P2 | Dikkat | 10 | Turuncu |
| P3 | Bilgi | 35 | Mavi |

### P1 — Kritik Bildirim

Kullanıcının hızlı biçimde fark etmesinin önemli olabileceği seslerdir.

- Siren
- Araç kornası
- Cam kırılması
- Bebek ağlaması
- Alarm

### P2 — Dikkat Bildirimi

Kullanıcının çevresel farkındalığını destekleyen seslerdir.

- Kapı tıklaması
- Köpek havlaması
- Tren
- Motor sesi
- Gök gürültüsü
- Ayak sesi
- Diğer dikkat kategorileri

### P3 — Bilgilendirme

Kritik veya dikkat kategorilerine dahil edilmeyen diğer çevresel seslerdir.

### Güven Skoru Eşikleri

| Öncelik | Güven Eşiği |
|---|---:|
| P1 — Kritik | %70 |
| P2 — Dikkat | %50 |
| P3 — Bilgi | %70 |

### Bildirim Karar Algoritması

```mermaid
flowchart TD
    A[Model Tahmini] --> B[Ses Kategorisi ve Güven Skoru]
    B --> C{Güven Eşiği Karşılandı mı?}
    C -->|Evet| D[Önceliğe Uygun Bildirim]
    C -->|Hayır| E{Kritik Ses mi?}
    E -->|Evet| F[Olası Kritik Ses Uyarısı]
    E -->|Hayır| G[Belirsiz Ses]
```

Kritik kategoride bulunan düşük güvenli tahminler tamamen göz ardı edilmemekte, kullanıcıya olası kritik ses uyarısı olarak sunulmaktadır.

Kritik olmayan ve güven eşiğini karşılamayan tahminlerde aktif bildirim oluşturulmamaktadır.

Belirlenen güven eşikleri prototip kapsamında kullanılan sezgisel tasarım kararlarıdır. Softmax güven skorları kalibre edilmiş doğruluk olasılıkları olarak değerlendirilmemektedir.

### Bildirim Yapılandırma Dosyaları

| Dosya | Açıklama |
|---|---|
| notification_config.json | Bildirim yapılandırmaları |
| sound_categories.csv | Ses kategorileri |
| notification_summary.csv | Bildirim değerlendirme sonuçları |
| notification_distribution.png | Bildirim türlerinin dağılımı |

Dosyalar [app](./app/) klasöründe bulunmaktadır.

![Bildirim Türlerinin Dağılımı](./app/notification_distribution.png)

## Kullanıcı Arayüzü

BEATs modeli ve bildirim karar mekanizması Gradio tabanlı bir kullanıcı arayüzünde birleştirilmiştir.

Kullanıcı arayüzü aşağıdaki işlevleri desteklemektedir:

- Mikrofon aracılığıyla ses kaydetme.
- Mevcut ses dosyasını yükleme.
- Ses kaydını analiz etme.
- Tahmin edilen ses kategorisini görüntüleme.
- Model güven skorunu görüntüleme.
- Bildirim önceliğini belirleme.
- Türkçe açıklayıcı bildirim mesajları sunma.
- Renk ve simgeler aracılığıyla bildirimleri görselleştirme.

Arayüz tasarımında bildirimlerin yalnızca renklerle değil, simgeler ve metinlerle de ifade edilmesi tercih edilmiştir.

Bu yaklaşım erişilebilirlik açısından farklı görsel algı ihtiyaçlarının desteklenmesini amaçlamaktadır.

## Kullanılan Teknolojiler

| Alan | Teknoloji |
|---|---|
| Programlama | Python |
| Derin Öğrenme | PyTorch |
| Ses İşleme | Librosa, Torchaudio |
| Transformer Modelleri | AST, BEATs |
| Önceden Eğitilmiş Modeller | Hugging Face Transformers |
| Veri Analizi | NumPy, Pandas |
| Model Değerlendirme | Scikit-learn |
| Veri Görselleştirme | Matplotlib |
| Kullanıcı Arayüzü | Gradio |
| Geliştirme Ortamı | Google Colab |
| Deneysel Dokümantasyon | Jupyter Notebook |
| Versiyon Kontrolü | GitHub |

## Proje Klasör Yapısı

```text
HearForMe/
│
├── app/
│   ├── notification_config.json
│   ├── notification_distribution.png
│   ├── notification_summary.csv
│   └── sound_categories.csv
│
├── data/
│   ├── processed/
│   │   ├── config.json
│   │   ├── meta.csv
│   │   └── norm_stats.json
│   └── real_world/
│       ├── processed/
│       └── raw/
│
├── models/
│   ├── baseline_cnn.pt
│   └── baseline_cnn_gain.pt
│
├── results/
│
├── src/
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── features.py
│
├── HearForMe (2).ipynb
├── HearForMe_Teknik_Rapor.pdf
└── README.md
```

Proje sunumu da repository ana dizininde bulunmaktadır.

Büyük model ağırlıkları, checkpoint ve işlenmiş veri dosyaları aşağıdaki bağlantılardan temin edilmelidir.

## Büyük Dosyalar ve Model Ağırlıkları

GitHub dosya boyutu sınırlamaları nedeniyle büyük veri ve model dosyaları Google Drive üzerinde saklanmaktadır.

### İşlenmiş Veri Dosyaları

| Dosya | Boyut | İndirme Bağlantısı |
|---|---:|---|
| logmel.npy | 257 MB | [İndir](https://drive.google.com/file/d/1rREdkbFX695KySth9xw21YDher0vfMC4/view) |
| waveforms_16k.npy | 320 MB | [İndir](https://drive.google.com/file/d/10SlXb5PnvHXetHRnthIbwOrC8kjAcgdd/view) |

Hedef klasör:

```text
data/processed/
```

### Eğitilmiş Model Ağırlıkları

| Model | Dosya | Boyut | İndirme |
|---|---|---:|---|
| Baseline CNN | baseline_cnn.pt | 4,77 MB | [GitHub](./models/baseline_cnn.pt) |
| CNN + Gain | baseline_cnn_gain.pt | 4,77 MB | [GitHub](./models/baseline_cnn_gain.pt) |
| AST | ast_partial_finetuned.pt | 345 MB | [Google Drive](https://drive.google.com/file/d/1sA4R77i7S4AE80-SBmqnksyMelVv-Dtj/view) |
| BEATs | beats_partial_finetuned.pt | 361,5 MB | [Google Drive](https://drive.google.com/file/d/1fmS5nySyEcLI4HU3Mr0FTUjh6o2FnkIC/view) |

Hedef klasör:

```text
models/
```

### BEATs Önceden Eğitilmiş Checkpoint

Dosya:

```text
BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt
```

Boyut: 363,15 MB

[Checkpoint Dosyasını İndir](https://drive.google.com/file/d/1DbA5Q-a_lQFya1CXzjKWngMs98Fsdrdt/view)

Hedef klasör:

```text
checkpoints/beats/
```

Gerekli klasörler mevcut değilse manuel olarak oluşturulmalıdır.

## Kurulum ve Çalıştırma

Proje Google Colab ortamında geliştirilmiştir.

### 1. Repository Dosyalarının İndirilmesi

GitHub üzerinden Code > Download ZIP seçeneği kullanılarak proje dosyaları indirilebilir.

Alternatif olarak:

```bash
git clone https://github.com/cerensinmec/HearForMe.git
```

### 2. Büyük Dosyaların Hazırlanması

Yukarıdaki bağlantılarda bulunan veri dosyaları, model ağırlıkları ve checkpoint dosyası indirilerek ilgili klasörlere yerleştirilmelidir.

### 3. Google Drive Ortamının Hazırlanması

HearForMe proje klasörü Google Drive ana dizinine yüklenmelidir.

Notebook içerisinde kullanılan proje yolu:

```python
PROJE_DIR = "/content/drive/MyDrive/HearForMe"
```

### 4. Google Colab Ortamının Hazırlanması

- HearForMe notebook dosyasını Google Colab ile açın.
- GPU çalışma ortamını etkinleştirin.
- Google Drive bağlantısını gerçekleştirin.
- Notebook içerisindeki bağımlılık kurulum hücrelerini çalıştırın.

### 5. Eğitim ve Değerlendirme

Notebook içerisindeki bölümler sırasıyla:

- Ortam kurulumu
- Veri setinin hazırlanması
- Keşifsel veri analizi
- Veri ön işleme
- CNN model eğitimi
- Gain Augmentation deneyleri
- AST model eğitimi
- BEATs model eğitimi
- Karşılaştırmalı model değerlendirmesi
- Görsel bildirim mekanizması
- Kullanıcı arayüzü ve canlı demo

### 6. Canlı Demo

Notebook'un 15. bölümünde bulunan canlı demo hücreleri kullanılarak eğitilmiş BEATs modeli ve Gradio kullanıcı arayüzü çalıştırılabilir.

Demo için tüm modellerin yeniden eğitilmesi yerine gerekli eğitilmiş model ağırlıklarının kullanılması mümkündür.

## Proje Ekibi ve Bireysel Katkılar

HearForMe, İstanbul Medeniyet Üniversitesi Bilgisayar Mühendisliği Bölümü Derin Öğrenme dersi kapsamında iki kişilik bir ekip tarafından geliştirilmiştir.

### Ceren Sinmeç

**Transformer Tabanlı Model Geliştirme, Deneysel Analiz ve Yapay Zekâ Uygulaması**

- Audio Spectrogram Transformer modelinin entegrasyonu ve eğitimi.
- BEATs modelinin entegrasyonu ve eğitimi.
- Transfer Learning ve Partial Fine-Tuning stratejilerinin uygulanması.
- Model katmanlarının ve eğitilebilir parametrelerin belirlenmesi.
- Hiperparametre ve optimizasyon yapılandırmalarının hazırlanması.
- Eğitim ve doğrulama performanslarının değerlendirilmesi.
- Veri sızıntısı ve genelleme performansı analizleri.
- Confusion Matrix ve sınıf bazlı performans analizleri.
- Tahmin güven skoru ve Top-3 Accuracy değerlendirmeleri.
- Transformer tabanlı modellerin gerçek ortam testleri.
- Kritik ses tespiti ve yanlış alarm analizleri.
- Model boyutu, eğitim ve çıkarım sürelerinin karşılaştırılması.
- Dört deneysel yaklaşımın karşılaştırmalı değerlendirilmesi.
- Nihai sınıflandırma modelinin belirlenmesi.
- Öncelik tabanlı görsel bildirim sisteminin geliştirilmesi.
- Güven skoru tabanlı bildirim karar algoritmasının geliştirilmesi.
- Türkçe ses kategorileri ve bildirim yapılandırmalarının oluşturulması.
- Gradio tabanlı kullanıcı arayüzünün geliştirilmesi.
- Model ve uygulama entegrasyonu.
- Canlı demo altyapısının hazırlanması.
- GitHub repository organizasyonu ve proje dokümantasyonu.

### Remle Kanal

**Veri Hazırlama, Keşifsel Veri Analizi ve CNN Tabanlı Model Geliştirme**

- ESC-50 veri setinin hazırlanması.
- Metadata ve sınıf dağılımlarının incelenmesi.
- Keşifsel veri analizlerinin gerçekleştirilmesi.
- Dalga formu ve Mel spektrogram görselleştirmeleri.
- Veri sızıntısı ve sessizlik oranı kontrolleri.
- Ses standardizasyonu ve özellik çıkarımı.
- Log-Mel spektrogramlarının hazırlanması.
- Veri bölümlendirme ve normalizasyon.
- Dataset ve DataLoader yapılarının oluşturulması.
- Baseline CNN mimarisinin geliştirilmesi.
- CNN eğitim altyapısının hazırlanması.
- Gain Augmentation yönteminin uygulanması.
- CNN modellerinin eğitimi ve değerlendirilmesi.
- CNN öğrenme eğrileri ve Confusion Matrix analizleri.
- CNN tabanlı gerçek ortam ses testleri.
- CNN ve Gain Augmentation sonuçlarının karşılaştırılması.

### Ortak Proje Çıktısı

Veri hazırlama ve CNN tabanlı referans model geliştirme çalışmaları, Transformer tabanlı model deneyleri ve erişilebilirlik odaklı uygulama katmanı ile birleştirilerek uçtan uca HearForMe prototipi oluşturulmuştur.

## Teknik Dokümantasyon

- [Teknik Proje Raporu](./HearForMe_Teknik_Rapor.pdf)
- [Jupyter Notebook](./HearForMe%20%282%29.ipynb)
- [Kaynak Kodları](./src/)
- [Deneysel Sonuçlar](./results/)
- [Bildirim Sistemi](./app/)
- [Model Ağırlıkları](./models/)
- [Proje Dosyalarının Tamamı — Google Drive](https://drive.google.com/drive/folders/127bDCb22fFPOmRp9igNJ8xmXQOIanjrV)

## Teknik Kazanımlar

Proje kapsamında aşağıdaki mühendislik ve yapay zekâ alanlarında uygulamalı çalışmalar gerçekleştirilmiştir:

- Audio Signal Processing
- Exploratory Data Analysis
- Deep Learning
- Convolutional Neural Networks
- Audio Transformers
- Transfer Learning
- Partial Fine-Tuning
- Hyperparameter Configuration
- Model Evaluation
- Error Analysis
- Data Leakage Analysis
- Confidence-Based Decision Systems
- AI Model Integration
- Accessibility-Oriented Application Development
- Experimental Research
- Technical Documentation
- Reproducible Machine Learning Workflows

## Sınırlılıklar

- ESC-50 veri seti 50 çevresel ses kategorisiyle sınırlıdır.
- Gerçek ortam testlerinin örnek sayısı sınırlıdır.
- Arka plan gürültüsü model performansını etkileyebilir.
- Aynı anda gerçekleşen birden fazla sesin ayrıştırılması mevcut sistemin temel kapsamı dışındadır.
- Softmax güven skorları kalibre edilmiş olasılıklar değildir.
- Bildirim güven eşikleri kapsamlı saha çalışmalarıyla doğrulanmamıştır.
- Transformer tabanlı modellerin hesaplama ve depolama maliyetleri CNN modellerine göre daha yüksektir.
- Sistem sürekli çalışan gerçek zamanlı bir güvenlik cihazı olarak doğrulanmamıştır.
- Ön eğitim verileriyle olası örtüşmeler tamamen dışlanamamaktadır.

HearForMe akademik bir araştırma ve uygulama prototipidir. Sertifikalı acil durum, sağlık veya güvenlik sistemlerinin yerine kullanılmamalıdır.

## Gelecek Çalışmalar

- Mobil uygulama entegrasyonu.
- Sürekli ve gerçek zamanlı ses analizi.
- Çoklu ses olaylarının eş zamanlı tespiti.
- Çevrimdışı model çalıştırma.
- Model quantization ve optimizasyon.
- Edge AI cihazlarına model dağıtımı.
- Akıllı saat ve giyilebilir cihaz entegrasyonu.
- Titreşim tabanlı bildirimler.
- Kişiselleştirilebilir bildirim öncelikleri.
- Güven skoru kalibrasyonu.
- Daha kapsamlı gerçek ortam veri setlerinin oluşturulması.
- İşitme engelli kullanıcılarla kullanılabilirlik testleri.

## Akademik Bilgiler

| Bilgi | Açıklama |
|---|---|
| Üniversite | İstanbul Medeniyet Üniversitesi |
| Bölüm | Bilgisayar Mühendisliği |
| Ders | BİL485 — Derin Öğrenme |
| Dönem | 2026–2027 Güz Dönemi |
| Proje | HearForMe |
| Ekip | Ceren Sinmeç & Remle Kanal |

## Kaynakça

1. Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification. ACM Multimedia.

   https://github.com/karolpiczak/ESC-50

2. Gong, Y., Chung, Y. A., & Glass, J. (2021). AST: Audio Spectrogram Transformer.

   https://arxiv.org/abs/2104.01778

3. Chen, S., et al. (2022). BEATs: Audio Pre-Training with Acoustic Tokenizers.

   https://arxiv.org/abs/2212.09058

4. Microsoft — BEATs.

   https://github.com/microsoft/unilm/tree/master/beats

5. PyTorch Documentation.

   https://pytorch.org/docs/stable/index.html

6. Hugging Face Transformers Documentation.

   https://huggingface.co/docs/transformers/

7. Librosa Documentation.

   https://librosa.org/doc/latest/

8. Gradio Documentation.

   https://www.gradio.app/docs

---

<div align="center">

### HearForMe

**Derin öğrenme ile daha erişilebilir bir yaşam.**

Ceren Sinmeç & Remle Kanal | 2026

</div>
