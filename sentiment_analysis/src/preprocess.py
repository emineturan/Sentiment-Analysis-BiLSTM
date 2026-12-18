"""
preprocess.py
-------------
IMDB veri setini yükler, temizler ve modele hazır hale getirir.
"""

import re
import numpy as np
from datasets import load_dataset
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# ── Sabit parametreler ──────────────────────────────────────────────────────
MAX_WORDS   = 10_000   # Sözlükteki maksimum kelime sayısı
MAX_LEN     = 200      # Her yorumun maksimum kelime uzunluğu
TEST_SPLIT  = 0.2      # Test verisi oranı


def clean_text(text: str) -> str:
    """Ham metni temizler."""
    text = text.lower()                          # Küçük harfe çevir
    text = re.sub(r"<.*?>", " ", text)           # HTML etiketlerini kaldır
    text = re.sub(r"[^a-z\s]", " ", text)       # Harf ve boşluk dışını kaldır
    text = re.sub(r"\s+", " ", text).strip()     # Fazla boşlukları temizle
    return text


def load_and_preprocess(verbose: bool = True):
    """
    IMDB veri setini indirir, ön işler ve token dizilerine dönüştürür.

    Döndürür
    --------
    X_train, X_test : np.ndarray  — padded token dizileri
    y_train, y_test : np.ndarray  — 0/1 etiketler
    tokenizer       : Tokenizer   — kaydedilmiş tokenizer nesnesi
    """
    if verbose:
        print("📥 IMDB veri seti yükleniyor...")

    dataset = load_dataset("imdb")

    train_texts  = [clean_text(x) for x in dataset["train"]["text"]]
    train_labels = np.array(dataset["train"]["label"])
    test_texts   = [clean_text(x) for x in dataset["test"]["text"]]
    test_labels  = np.array(dataset["test"]["label"])

    if verbose:
        print(f"   ✔ Eğitim: {len(train_texts)} yorum  |  Test: {len(test_texts)} yorum")

    # ── Tokenization ────────────────────────────────────────────────────────
    if verbose:
        print("🔤 Tokenization yapılıyor...")

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)          # Yalnızca train üzerinde fit!

    X_train = tokenizer.texts_to_sequences(train_texts)
    X_test  = tokenizer.texts_to_sequences(test_texts)

    # ── Padding ─────────────────────────────────────────────────────────────
    X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post", truncating="post")
    X_test  = pad_sequences(X_test,  maxlen=MAX_LEN, padding="post", truncating="post")

    if verbose:
        vocab_size = len(tokenizer.word_index) + 1
        print(f"   ✔ Sözlük boyutu : {vocab_size:,}")
        print(f"   ✔ Dizi uzunluğu : {MAX_LEN}")
        print(f"   ✔ X_train shape : {X_train.shape}")
        print(f"   ✔ X_test  shape : {X_test.shape}")

    # ── Tokenizer'ı kaydet ──────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    with open("models/tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    if verbose:
        print("💾 Tokenizer 'models/tokenizer.pkl' dosyasına kaydedildi.")

    return X_train, X_test, train_labels, test_labels, tokenizer


if __name__ == "__main__":
    load_and_preprocess()
