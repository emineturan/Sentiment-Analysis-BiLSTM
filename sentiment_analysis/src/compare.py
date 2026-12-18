"""
compare.py
----------
LSTM ve BiLSTM modellerini aynı veri üzerinde eğitip karşılaştırır.
Grafik ve tablo olarak sonuçları sunar.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import classification_report, roc_auc_score, roc_curve

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

from preprocess import load_and_preprocess
from model import build_lstm, build_bilstm

BATCH_SIZE = 64
EPOCHS     = 10


def train_model(model, X_train, y_train):
    """Modeli eğitir ve history döndürür."""
    cb = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=[cb],
        verbose=1,
    )
    return history


def compare():
    # ── Veri ────────────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, _ = load_and_preprocess()

    # ── Modeller ────────────────────────────────────────────────────────────
    models = {
        "LSTM":   build_lstm(),
        "BiLSTM": build_bilstm(),
    }
    histories = {}
    metrics   = {}

    for name, model in models.items():
        print(f"\n{'='*50}\n  Eğitim: {name}\n{'='*50}")
        hist = train_model(model, X_train, y_train)
        histories[name] = hist

        loss, acc   = model.evaluate(X_test, y_test, verbose=0)
        y_prob      = model.predict(X_test, verbose=0).flatten()
        y_pred      = (y_prob > 0.5).astype(int)
        auc         = roc_auc_score(y_test, y_prob)

        metrics[name] = {
            "loss":     loss,
            "accuracy": acc,
            "auc":      auc,
            "y_prob":   y_prob,
            "y_pred":   y_pred,
        }

        # Modeli kaydet
        os.makedirs("models", exist_ok=True)
        model.save(f"models/{name}_Model.keras")
        print(f"  ✔ {name} kaydedildi.  Acc={acc:.4f}  AUC={auc:.4f}")

    # ── Karşılaştırma Grafikleri ─────────────────────────────────────────────
    os.makedirs("plots", exist_ok=True)
    colors = {"LSTM": "#2196F3", "BiLSTM": "#E91E63"}

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("LSTM vs BiLSTM — Karşılaştırma", fontsize=16, fontweight="bold")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ax_acc  = fig.add_subplot(gs[0, 0])
    ax_loss = fig.add_subplot(gs[0, 1])
    ax_roc  = fig.add_subplot(gs[0, 2])
    ax_bar  = fig.add_subplot(gs[1, :])

    for name, hist in histories.items():
        c = colors[name]
        ax_acc.plot(hist.history["val_accuracy"], label=name, color=c, linewidth=2)
        ax_loss.plot(hist.history["val_loss"],    label=name, color=c, linewidth=2)
        fpr, tpr, _ = roc_curve(y_test, metrics[name]["y_prob"])
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={metrics[name]['auc']:.3f})", color=c, linewidth=2)

    for ax, title in [(ax_acc, "Val Accuracy"), (ax_loss, "Val Loss")]:
        ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
        ax.set_xlabel("Epoch")

    ax_roc.plot([0,1],[0,1],"k--", linewidth=1)
    ax_roc.set_title("ROC Eğrisi"); ax_roc.legend(); ax_roc.grid(alpha=0.3)
    ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")

    # Metrik çubuğu
    metric_names = ["accuracy", "auc"]
    x = np.arange(len(metric_names))
    width = 0.3
    for i, (name, m) in enumerate(metrics.items()):
        vals = [m["accuracy"], m["auc"]]
        bars = ax_bar.bar(x + i*width, vals, width, label=name, color=colors[name], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax_bar.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=9)

    ax_bar.set_xticks(x + width/2)
    ax_bar.set_xticklabels(["Test Accuracy", "ROC-AUC"])
    ax_bar.set_ylim(0.8, 1.0)
    ax_bar.set_title("Metrik Karşılaştırması")
    ax_bar.legend(); ax_bar.grid(axis="y", alpha=0.3)

    plt.savefig("plots/comparison.png", dpi=150, bbox_inches="tight")
    print("\n📊 Karşılaştırma grafiği: plots/comparison.png")
    plt.show()

    # ── Tablo Özeti ──────────────────────────────────────────────────────────
    print("\n" + "="*40)
    print(f"{'Model':<10} {'Accuracy':>10} {'AUC':>8} {'Loss':>8}")
    print("-"*40)
    for name, m in metrics.items():
        print(f"{name:<10} {m['accuracy']:>10.4f} {m['auc']:>8.4f} {m['loss']:>8.4f}")
    print("="*40)


if __name__ == "__main__":
    compare()
