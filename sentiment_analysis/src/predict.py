"""
predict.py
----------
Eğitilmiş modeli kullanarak yeni yorumları analiz eder.
Komut satırından çalıştırılır veya import edilir.
"""

import re
import sys
import os
import pickle
import numpy as np

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import MAX_LEN, clean_text

# ── Yüklenecek model (train.py'deki MODEL_TYPE ile aynı olmalı) ─────────────
DEFAULT_MODEL = "models/BiLSTM_Model.keras"   # veya "models/LSTM_Model.keras"
TOKENIZER_PATH = "models/tokenizer.pkl"


def load_artifacts(model_path: str = DEFAULT_MODEL):
    """Model ve tokenizer'ı diskten yükler."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model bulunamadı: {model_path}\n"
            "Lütfen önce 'python src/train.py' komutunu çalıştırın."
        )
    model     = tf.keras.models.load_model(model_path)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict(texts: list[str], model=None, tokenizer=None, model_path: str = DEFAULT_MODEL):
    """
    Verilen yorum listesi için duygu tahmini yapar.

    Parametreler
    ------------
    texts      : Analiz edilecek yorumlar listesi
    model      : Önceden yüklenmiş model (None ise diskten yüklenir)
    tokenizer  : Önceden yüklenmiş tokenizer

    Döndürür
    --------
    list[dict] : Her yorum için {"text", "sentiment", "confidence"} sözlükleri
    """
    if model is None or tokenizer is None:
        model, tokenizer = load_artifacts(model_path)

    # Ön işleme
    cleaned  = [clean_text(t) for t in texts]
    seqs     = tokenizer.texts_to_sequences(cleaned)
    padded   = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")

    # Tahmin
    probs = model.predict(padded, verbose=0).flatten()

    results = []
    for original, prob in zip(texts, probs):
        sentiment  = "POZİTİF 😊" if prob >= 0.5 else "NEGATİF 😞"
        confidence = prob if prob >= 0.5 else 1 - prob
        results.append({
            "text":       original,
            "sentiment":  sentiment,
            "confidence": float(confidence),
            "raw_score":  float(prob),
        })
    return results


def interactive_demo(model_path: str = DEFAULT_MODEL):
    """Terminalden yorum girip anlık tahmin almayı sağlar."""
    print("=" * 55)
    print("  🎬 Film Yorumu Duygu Analizi — Demo")
    print("  Çıkmak için 'q' veya 'quit' yazın.")
    print("=" * 55)

    model, tokenizer = load_artifacts(model_path)

    while True:
        print()
        user_input = input("Yorumunuzu girin: ").strip()
        if user_input.lower() in ("q", "quit", "exit", "çık"):
            print("Çıkılıyor...")
            break
        if not user_input:
            continue

        result = predict([user_input], model, tokenizer)[0]
        print(f"  ➤ Duygu    : {result['sentiment']}")
        print(f"  ➤ Güven    : %{result['confidence']*100:.1f}")
        print(f"  ➤ Ham skor : {result['raw_score']:.4f}  (0=negatif, 1=pozitif)")


if __name__ == "__main__":
    # Örnek kullanım: python src/predict.py
    # Özel model: python src/predict.py models/LSTM_Model.keras

    model_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL

    # Örnek yorumlar
    sample_reviews = [
        "This movie was absolutely fantastic! The acting was superb and the story was gripping.",
        "Terrible film. I wasted two hours of my life. The plot made no sense.",
        "It was okay, not the best but not the worst either.",
        "One of the best films I have ever seen. A true masterpiece!",
    ]

    print("\n📝 Örnek Tahminler:\n" + "-" * 50)
    model, tokenizer = load_artifacts(model_path)
    results = predict(sample_reviews, model, tokenizer)

    for r in results:
        print(f"\nYorum : {r['text'][:70]}...")
        print(f"Sonuç : {r['sentiment']}  (güven: %{r['confidence']*100:.1f})")

    print("\n" + "=" * 50)
    interactive_demo(model_path)
