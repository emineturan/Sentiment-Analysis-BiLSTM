"""
app.py
------
Flask web sunucusu — duygu analizi API'si.
Çalıştırmak için: python app.py
"""

import os
import sys
import re
import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template_string
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from model import build_bilstm
import numpy as np

# ── TensorFlow / Keras ──────────────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # TF loglarını sustur
import tensorflow as tf
from keras.preprocessing.sequence import pad_sequences

# ── Sabitler ────────────────────────────────────────────────────────────────
MAX_LEN        = 200
MODEL_PATH = os.path.join("src", "models", "BiLSTM_Model.h5")
TOKENIZER_PATH = os.path.join("src", "models", "tokenizer.pkl")

app = Flask(__name__)

# ── Model & Tokenizer Yükleme ───────────────────────────────────────────────
print("⏳ Model yükleniyor...")
try:
    model = build_bilstm()
    model.predict(np.zeros((1, 200), dtype="int32"), verbose=0)
    model.load_weights(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    print("✅ Model hazır!")
except FileNotFoundError:
    print("❌ Model bulunamadı! Önce 'python src/train.py bilstm' çalıştırın.")
    model, tokenizer = None, None


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def analyze(text: str) -> dict:
    if model is None:
        return {"error": "Model yüklenmedi. Önce eğitim yapın."}
    cleaned = clean_text(text)
    seq     = tokenizer.texts_to_sequences([cleaned])
    padded  = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    prob    = float(model.predict(padded, verbose=0)[0][0])
    positive = prob >= 0.5
    confidence = prob if positive else 1 - prob
    return {
        "sentiment":  "POZİTİF" if positive else "NEGATİF",
        "positive":   positive,
        "confidence": round(confidence * 100, 1),
        "score":      round(prob, 4),
    }


# ── HTML Şablonu ────────────────────────────────────────────────────────────
HTML = open(os.path.join(os.path.dirname(__file__), "templates", "index.html"), encoding="utf-8").read()


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/analyze", methods=["POST"])
def analyze_endpoint():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Metin boş olamaz."})
    result = analyze(text)
    return jsonify(result)


if __name__ == "__main__":
    print("\n🎬 CineScope başlatılıyor...")
    print("   Tarayıcıda aç: http://127.0.0.1:5000\n")
    app.run(debug=False, port=5000)
