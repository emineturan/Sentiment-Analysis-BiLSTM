# 🎬 Film Yorumu Duygu Analizi — LSTM & BiLSTM

> **NLP Dersi Proje** | TensorFlow/Keras | IMDB Veri Seti

---

## 📋 Proje Özeti

Bu projede IMDB veri setindeki 50.000 film yorumu kullanılarak **LSTM** ve **BiLSTM** modelleriyle ikili duygu analizi (pozitif / negatif) yapılmaktadır.

| Özellik | Detay |
|---|---|
| Veri Seti | IMDB Movie Reviews (50K yorum) |
| Görev | İkili Sınıflandırma (Pozitif / Negatif) |
| Modeller | LSTM, Bidirectional LSTM (BiLSTM) |
| Framework | TensorFlow / Keras |
| Dil | Python 3.10+ |

---

## 📁 Dosya Yapısı

```
sentiment_analysis/
│
├── src/
│   ├── preprocess.py   # Veri temizleme, tokenization, padding
│   ├── model.py        # LSTM ve BiLSTM mimarileri
│   ├── train.py        # Model eğitimi + görselleştirme
│   ├── predict.py      # Tahmin ve interaktif demo
│   └── compare.py      # LSTM vs BiLSTM karşılaştırması
│
├── models/             # Eğitim sonrası otomatik oluşur
│   ├── tokenizer.pkl
│   ├── LSTM_Model.keras
│   └── BiLSTM_Model.keras
│
├── plots/              # Grafikler otomatik oluşur
│   ├── BiLSTM_Model_history.png
│   ├── BiLSTM_Model_confusion_matrix.png
│   └── comparison.png
│
├── requirements.txt
└── README.md
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Sanal Ortam Oluştur (Windows)
```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Kütüphaneleri Yükle
```bash
pip install -r requirements.txt
```

### 3. Tek Model Eğit (BiLSTM — önerilen)
```bash
cd src
python train.py bilstm
```
Yalnızca LSTM için:
```bash
python train.py lstm
```

### 4. İki Modeli Karşılaştır
```bash
python compare.py
```

### 5. Kendi Yorumunu Dene
```bash
python predict.py
```

---

## 🧠 Model Mimarileri

### LSTM
```
Embedding(10000, 64)
    ↓
SpatialDropout1D(0.3)
    ↓
LSTM(64)        ← soldan sağa sıralı bilgi
    ↓
Dropout(0.3)
    ↓
Dense(1, sigmoid)
```

### BiLSTM
```
Embedding(10000, 64)
    ↓
SpatialDropout1D(0.3)
    ↓
Bidirectional(LSTM(64))   ← soldan sağa + sağdan sola
    ↓
Dropout(0.3)
    ↓
Dense(1, sigmoid)
```

> **BiLSTM neden daha iyi?**  
> Bir cümlede kelimenin anlamı hem önceki hem sonraki kelimelerden etkilenir.  
> BiLSTM her iki yönü de öğrendiği için bağlamı daha iyi yakalar.

---

## 📊 Beklenen Sonuçlar

| Model | Test Accuracy | ROC-AUC |
|---|---|---|
| LSTM | ~%87 | ~0.94 |
| BiLSTM | ~%88-89 | ~0.95 |

---

## 📚 Kullanılan Kütüphaneler

- **TensorFlow/Keras** — Derin öğrenme modeli
- **Hugging Face datasets** — IMDB veri seti
- **scikit-learn** — Değerlendirme metrikleri
- **matplotlib / seaborn** — Görselleştirme
