"""
model.py
--------
LSTM ve BiLSTM model mimarilerini tanımlar.
"""

from keras.models import Sequential
from keras.layers import (
    Embedding, LSTM, Bidirectional, Dense, Dropout, SpatialDropout1D
)
from keras.optimizers import Adam
MAX_WORDS = 10000
MAX_LEN   = 200


EMBED_DIM = 64    # Embedding boyutu


def build_lstm(lstm_units: int = 64, dropout_rate: float = 0.3) -> Sequential:
    """
    Tek yönlü LSTM modeli.

    Mimari
    ------
    Embedding → SpatialDropout → LSTM → Dropout → Dense(1, sigmoid)
    """
    model = Sequential([
        # 1. Katman: Her kelimeyi 64 boyutlu vektöre dönüştür
        Embedding(input_dim=MAX_WORDS, output_dim=EMBED_DIM, input_length=MAX_LEN),

        # 2. Katman: Embedding çıktısında dropout (overfitting'i azaltır)
        SpatialDropout1D(dropout_rate),

        # 3. Katman: LSTM — sıralı bağımlılıkları öğrenir
        LSTM(units=lstm_units, dropout=0.2, recurrent_dropout=0.2),

        # 4. Katman: Dropout
        Dropout(dropout_rate),

        # 5. Katman: Çıkış (0 = negatif, 1 = pozitif)
        Dense(1, activation="sigmoid"),
    ], name="LSTM_Model")

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_bilstm(lstm_units: int = 64, dropout_rate: float = 0.3) -> Sequential:
    """
    Çift yönlü (Bidirectional) LSTM modeli.

    LSTM yalnızca soldan sağa okurken, BiLSTM aynı zamanda
    sağdan sola da okur → daha zengin bağlam temsili.

    Mimari
    ------
    Embedding → SpatialDropout → BiLSTM → Dropout → Dense(1, sigmoid)
    """
    model = Sequential([
        Embedding(input_dim=MAX_WORDS, output_dim=EMBED_DIM, input_length=MAX_LEN),
        SpatialDropout1D(dropout_rate),

        # Bidirectional sarmalayıcısı LSTM'i iki yönde çalıştırır
        Bidirectional(LSTM(units=lstm_units, dropout=0.2, recurrent_dropout=0.2)),

        Dropout(dropout_rate),
        Dense(1, activation="sigmoid"),
    ], name="BiLSTM_Model")

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


if __name__ == "__main__":
    lstm   = build_lstm()
    bilstm = build_bilstm()

    print("\n─── LSTM Mimarisi ───")
    lstm.summary()

    print("\n─── BiLSTM Mimarisi ───")
    bilstm.summary()
