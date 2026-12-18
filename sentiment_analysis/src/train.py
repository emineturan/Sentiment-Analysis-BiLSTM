"""
train.py
--------
BiLSTM modelini egitir, kaydeder ve tum metrikleri gorsellestir.
Calistir: python train.py bilstm  (src klasoründen)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Qt/GUI olmadan grafik kaydet
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_and_preprocess
from model import build_lstm, build_bilstm

# ── Parametreler ─────────────────────────────────────────────────────────────
BATCH_SIZE = 64
EPOCHS     = 10
PLOTS_DIR  = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)

# ── Renk paleti ──────────────────────────────────────────────────────────────
C_POS   = "#2d7a47"
C_NEG   = "#c8432a"
C_BLUE  = "#2d4a7a"
C_BG    = "#faf9f6"
C_GRID  = "#e8e4de"

plt.rcParams.update({
    "figure.facecolor": C_BG,
    "axes.facecolor":   C_BG,
    "axes.edgecolor":   C_GRID,
    "axes.labelcolor":  "#333",
    "xtick.color":      "#666",
    "ytick.color":      "#666",
    "text.color":       "#222",
    "grid.color":       C_GRID,
    "grid.linewidth":   0.8,
    "font.family":      "sans-serif",
})


# ─────────────────────────────────────────────────────────────────────────────
# 1. Egitim Grafigi
# ─────────────────────────────────────────────────────────────────────────────
def plot_training(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — Egitim Sureci", fontsize=14, fontweight="bold", y=1.02)

    epochs = range(1, len(history.history["accuracy"]) + 1)

    # Accuracy
    axes[0].plot(epochs, history.history["accuracy"],     color=C_BLUE,  linewidth=2.5, label="Egitim")
    axes[0].plot(epochs, history.history["val_accuracy"], color=C_POS,   linewidth=2.5, linestyle="--", label="Dogrulama")
    axes[0].fill_between(epochs, history.history["accuracy"], history.history["val_accuracy"], alpha=0.07, color=C_BLUE)
    axes[0].set_title("Dogruluk (Accuracy)", fontweight="bold", pad=10)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(framealpha=0.8); axes[0].grid(True, alpha=0.5)
    axes[0].set_ylim(0.5, 1.0)

    # Loss
    axes[1].plot(epochs, history.history["loss"],     color=C_NEG,  linewidth=2.5, label="Egitim")
    axes[1].plot(epochs, history.history["val_loss"], color="#e8923a", linewidth=2.5, linestyle="--", label="Dogrulama")
    axes[1].fill_between(epochs, history.history["loss"], history.history["val_loss"], alpha=0.07, color=C_NEG)
    axes[1].set_title("Kayip (Loss)", fontweight="bold", pad=10)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(framealpha=0.8); axes[1].grid(True, alpha=0.5)

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{model_name}_1_training.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Kaydedildi: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — Karmasiklik Matrisi", fontsize=14, fontweight="bold")

    labels = ["Negatif", "Pozitif"]

    # Sayisal
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor="#ddd",
                annot_kws={"size": 16, "weight": "bold"},
                ax=axes[0])
    axes[0].set_title("Tahmin Sayilari", fontweight="bold", pad=10)
    axes[0].set_ylabel("Gercek Etiket"); axes[0].set_xlabel("Tahmin Edilen")

    # Yuzdesel
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Greens",
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor="#ddd",
                annot_kws={"size": 14},
                ax=axes[1])
    axes[1].set_title("Tahmin Yuzdeleri (%)", fontweight="bold", pad=10)
    axes[1].set_ylabel("Gercek Etiket"); axes[1].set_xlabel("Tahmin Edilen")

    # Aciklama kutusu
    tn, fp, fn, tp = cm.ravel()
    info = (f"TP={tp:,}  TN={tn:,}\nFP={fp:,}  FN={fn:,}")
    fig.text(0.5, -0.04, info, ha="center", fontsize=11, color="#555",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#f3f0ea", edgecolor="#ddd"))

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{model_name}_2_confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Kaydedildi: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. ROC & AUC Egrisi
# ─────────────────────────────────────────────────────────────────────────────
def plot_roc(y_true, y_prob, model_name):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    # En iyi esik degeri (Youden's J)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thr = thresholds[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — ROC & Precision-Recall Egrisi", fontsize=14, fontweight="bold")

    # ROC egrisi
    axes[0].plot(fpr, tpr, color=C_BLUE, linewidth=2.5,
                 label=f"ROC Egrisi (AUC = {roc_auc:.4f})")
    axes[0].fill_between(fpr, tpr, alpha=0.08, color=C_BLUE)
    axes[0].plot([0,1],[0,1], "k--", linewidth=1, alpha=0.4, label="Rastgele Siniflandirici")
    axes[0].scatter(fpr[best_idx], tpr[best_idx], color=C_NEG, s=100, zorder=5,
                    label=f"En iyi esik = {best_thr:.3f}")
    axes[0].set_title("ROC Egrisi", fontweight="bold", pad=10)
    axes[0].set_xlabel("Yanlis Pozitif Orani (FPR)")
    axes[0].set_ylabel("Dogru Pozitif Orani (TPR)")
    axes[0].legend(framealpha=0.8, fontsize=10)
    axes[0].grid(True, alpha=0.5)
    axes[0].set_xlim([0,1]); axes[0].set_ylim([0,1.02])

    # Precision-Recall egrisi
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(rec, prec)
    axes[1].plot(rec, prec, color=C_POS, linewidth=2.5,
                 label=f"PR Egrisi (AUC = {pr_auc:.4f})")
    axes[1].fill_between(rec, prec, alpha=0.08, color=C_POS)
    baseline = np.sum(y_true) / len(y_true)
    axes[1].axhline(baseline, color="gray", linestyle="--", linewidth=1,
                    label=f"Temel cizgi ({baseline:.2f})")
    axes[1].set_title("Precision-Recall Egrisi", fontweight="bold", pad=10)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].legend(framealpha=0.8, fontsize=10)
    axes[1].grid(True, alpha=0.5)
    axes[1].set_xlim([0,1]); axes[1].set_ylim([0,1.02])

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{model_name}_3_roc_auc.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Kaydedildi: {path}")
    return roc_auc


# ─────────────────────────────────────────────────────────────────────────────
# 4. Metrik Ozet Grafigi
# ─────────────────────────────────────────────────────────────────────────────
def plot_metrics_summary(report_dict, roc_auc, model_name):
    classes = ["Negatif", "Pozitif"]
    metrics = ["precision", "recall", "f1-score"]
    metric_labels = ["Precision", "Recall", "F1-Score"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — Metrik Ozeti", fontsize=14, fontweight="bold")

    # Sinif bazli metrikler (gruplu bar)
    x = np.arange(len(metrics))
    width = 0.3
    colors = [C_NEG, C_POS]

    for i, (cls, label) in enumerate(zip(["negative", "positive"], classes)):
        vals = [report_dict[cls][m] for m in metrics]
        bars = axes[0].bar(x + i*width, vals, width, label=label,
                           color=colors[i], alpha=0.85, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                         f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    axes[0].set_xticks(x + width/2)
    axes[0].set_xticklabels(metric_labels)
    axes[0].set_ylim(0.7, 1.05)
    axes[0].set_title("Sinif Bazli Metrikler", fontweight="bold", pad=10)
    axes[0].legend(framealpha=0.8)
    axes[0].grid(True, axis="y", alpha=0.5)

    # Genel metrikler (yatay bar)
    overall_names  = ["Accuracy", "Macro F1", "Weighted F1", "ROC-AUC"]
    overall_values = [
        report_dict["accuracy"],
        report_dict["macro avg"]["f1-score"],
        report_dict["weighted avg"]["f1-score"],
        roc_auc,
    ]
    bar_colors = [C_BLUE, C_POS, C_POS, "#b8903a"]
    bars = axes[1].barh(overall_names, overall_values, color=bar_colors, alpha=0.85,
                        edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, overall_values):
        axes[1].text(val + 0.003, bar.get_y()+bar.get_height()/2,
                     f"{val:.4f}", va="center", fontsize=11, fontweight="bold")
    axes[1].set_xlim(0.7, 1.05)
    axes[1].set_title("Genel Metrikler", fontweight="bold", pad=10)
    axes[1].grid(True, axis="x", alpha=0.5)
    axes[1].invert_yaxis()

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{model_name}_4_metrics_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Kaydedildi: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Ana Egitim Fonksiyonu
# ─────────────────────────────────────────────────────────────────────────────
def train(model_type="bilstm"):
    # 1. Veri
    X_train, X_test, y_train, y_test, _ = load_and_preprocess()

    # 2. Model
    model = build_bilstm() if model_type == "bilstm" else build_lstm()
    model_name = model.name
    print(f"\nModel: {model_name}")
    model.summary()

    # 3. Callbacks
    model_path = f"models/{model_name}.h5"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ModelCheckpoint(model_path, monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    # 4. Egitim
    print(f"\nEgitim basliyor... (max {EPOCHS} epoch, batch={BATCH_SIZE})\n")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    # 5. Test
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    y_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    report = classification_report(
        y_test, y_pred,
        target_names=["Negatif", "Pozitif"],
        output_dict=True
    )
    report_str = classification_report(
        y_test, y_pred,
        target_names=["Negatif", "Pozitif"]
    )

    # 6. Terminal Ciktisi
    print("\n" + "="*55)
    print(f"  MODEL: {model_name}")
    print("="*55)
    print(f"  Test Loss        : {loss:.4f}")
    print(f"  Test Accuracy    : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  Macro F1-Score   : {report['macro avg']['f1-score']:.4f}")
    print(f"  Weighted F1-Score: {report['weighted avg']['f1-score']:.4f}")
    print("="*55)
    print("\nSINIFLANDIRMA RAPORU:\n")
    print(report_str)

    # 7. Gorseller
    print("\nGrafikler kaydediliyor...")
    plot_training(history, model_name)
    plot_confusion(y_test, y_pred, model_name)
    roc_auc = plot_roc(y_test, y_prob, model_name)
    # report dict anahtarlarini kucuk harfe cevir
    report_lower = {
        "negative":     report["Negatif"],
        "positive":     report["Pozitif"],
        "accuracy":     report["accuracy"],
        "macro avg":    report["macro avg"],
        "weighted avg": report["weighted avg"],
    }
    plot_metrics_summary(report_lower, roc_auc, model_name)

    print(f"\nTum grafikler '{PLOTS_DIR}/' klasorune kaydedildi:")
    print(f"  {model_name}_1_training.png        -> Egitim sureci")
    print(f"  {model_name}_2_confusion_matrix.png -> Karmasiklik matrisi")
    print(f"  {model_name}_3_roc_auc.png          -> ROC & PR egrisi")
    print(f"  {model_name}_4_metrics_summary.png  -> Metrik ozeti")
    print(f"\nModel kaydedildi: models/{model_name}.h5")
    return model, history


if __name__ == "__main__":
    mtype = sys.argv[1] if len(sys.argv) > 1 else "bilstm"
    train(mtype)