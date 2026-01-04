# 🤖 HuggingFace Model Benchmark - Streamlit Uygulaması

Bu proje, Streamlit framework'ünü tanıtmak amacıyla oluşturulmuş bir HuggingFace text-to-text model benchmark uygulamasıdır.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40.0-red.svg)
![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Transformers-yellow.svg)

## 📋 Özellikler

- **Model Karşılaştırması**: Farklı T5 ve FLAN-T5 modellerini karşılaştırın
- **Çoklu Görev Desteği**: Çeviri, özetleme ve soru cevaplama görevleri
- **Performans Metrikleri**: Çıkarım süresi, yükleme süresi ve bellek kullanımı
- **İnteraktif Grafikler**: Plotly ile oluşturulmuş görselleştirmeler
- **Modern UI**: Koyu tema ile şık ve kullanıcı dostu arayüz

## 🚀 Kurulum

### 1. Sanal Ortam Oluşturma

```bash
# Sanal ortam oluştur
python3 -m venv venv

# Aktive et (macOS/Linux)
source venv/bin/activate

# Aktive et (Windows)
.\venv\Scripts\activate
```

### 2. Bağımlılıkları Yükleme

```bash
pip install -r requirements.txt
```

### 3. Uygulamayı Çalıştırma

```bash
streamlit run app.py
```

Uygulama varsayılan olarak `http://localhost:8501` adresinde açılacaktır.

## 📁 Proje Yapısı

```
makale/
├── venv/                   # Sanal ortam
├── src/
│   ├── __init__.py        # Paket başlatıcı
│   ├── config.py          # Yapılandırma ayarları
│   ├── models.py          # HuggingFace model yönetimi
│   ├── benchmark.py       # Benchmark mantığı
│   └── utils.py           # Yardımcı fonksiyonlar
├── app.py                 # Ana Streamlit uygulaması
├── requirements.txt       # Bağımlılıklar
└── README.md             # Bu dosya
```

## 🧪 Desteklenen Modeller

| Model | Açıklama | Boyut |
|-------|----------|-------|
| T5-Small | Google'ın küçük T5 modeli | ~60M parametre |
| T5-Base | Google'ın orta boyutlu T5 modeli | ~220M parametre |
| FLAN-T5-Small | Instruction-tuned T5 (küçük) | ~80M parametre |
| FLAN-T5-Base | Instruction-tuned T5 (orta) | ~250M parametre |

## 📊 Benchmark Görevleri

1. **Çeviri (EN→DE)**: İngilizce'den Almanca'ya çeviri
2. **Özetleme**: Metin özetleme
3. **Soru Cevaplama**: Bağlam tabanlı soru cevaplama

## 🎨 Ekran Görüntüleri

Uygulama aşağıdaki bileşenleri içerir:

- **Sidebar**: Model ve görev seçimi
- **Model Kartları**: Mevcut modeller hakkında bilgi
- **Benchmark Sonuçları**: Metrikler ve grafikler
- **Detaylı Tablo**: Tüm sonuçların listesi

## 🛠️ Teknik Detaylar

### Kullanılan Teknolojiler

- **Streamlit**: Web arayüzü
- **Transformers**: HuggingFace model yönetimi
- **PyTorch**: Derin öğrenme backend
- **Plotly**: İnteraktif grafikler
- **Pandas**: Veri işleme
- **psutil**: Sistem kaynak izleme

### Clean Code Prensipleri

- ✅ Single Responsibility Principle (SRP)
- ✅ Dataclass kullanımı
- ✅ Type hints
- ✅ Docstrings
- ✅ Modüler yapı

## 📝 Lisans

MIT License

## 🤝 Katkıda Bulunma

1. Bu repo'yu fork edin
2. Feature branch oluşturun (`git checkout -b feature/amazing-feature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add amazing feature'`)
4. Branch'inizi push edin (`git push origin feature/amazing-feature`)
5. Pull Request açın

---

⭐ Bu proje size yardımcı olduysa yıldız vermeyi unutmayın!

