"""
swaragalu_6040_eval.py
=======================
Random Split Evaluation — Swaragalu (Vowels) ONLY — 60:40 split.

Outputs saved to:
  models/bilstm_results/random_split/swaragalu/60_40/

Usage:
    python swaragalu_6040_eval.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import LabelBinarizer, label_binarize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, top_k_accuracy_score,
    precision_recall_curve, average_precision_score,
    mean_squared_error, mean_absolute_error, r2_score,
)

from config import (
    NUM_SWARAGALU_CLASSES, SWARAGALU_LABELS,
    FEATURE_SIZE, SEQUENCE_LENGTH,
    MODEL_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE, RANDOM_SEED,
)
from dataset import build_swaragalu_dataset
from utils import (
    log, kannada_fig_setup,
    save_confusion_matrix, save_results_table,
)

kannada_fig_setup()

TRAIN_RATIO = 0.60
TEST_RATIO  = 0.40
SPLIT_TAG   = "60_40"
SPLIT_DIR   = os.path.join(MODEL_DIR, "random_split", "swaragalu", SPLIT_TAG)
os.makedirs(SPLIT_DIR, exist_ok=True)


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model():
    inp = layers.Input(shape=(SEQUENCE_LENGTH, FEATURE_SIZE))
    x   = layers.Masking(mask_value=0.0)(inp)
    x   = layers.Bidirectional(layers.LSTM(128, return_sequences=True,
          kernel_regularizer=regularizers.l2(1e-5)))(x)
    x   = layers.Dropout(0.35)(x)
    x   = layers.Bidirectional(layers.LSTM(64,
          kernel_regularizer=regularizers.l2(1e-5)))(x)
    x   = layers.Dropout(0.30)(x)
    x   = layers.Dense(128)(x);  x = layers.LeakyReLU(0.1)(x)
    x   = layers.BatchNormalization()(x);  x = layers.Dropout(0.30)(x)
    x   = layers.Dense(64)(x);   x = layers.LeakyReLU(0.1)(x)
    x   = layers.BatchNormalization()(x);  x = layers.Dropout(0.25)(x)
    out = layers.Dense(NUM_SWARAGALU_CLASSES, activation="softmax")(x)
    m   = models.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.RMSprop(
            learning_rate=LEARNING_RATE, rho=0.9, clipnorm=1.0),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"])
    return m


# ── Plotting helpers ───────────────────────────────────────────────────────────

def plot_history(history):
    kannada_fig_setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"],     label="Train", lw=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   lw=2, ls="--")
    axes[0].set_title("Swaragalu BiLSTM — Accuracy (60:40)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].plot(history.history["loss"],     label="Train", lw=2)
    axes[1].plot(history.history["val_loss"], label="Val",   lw=2, ls="--")
    axes[1].set_title("Swaragalu BiLSTM — Loss (60:40)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(SPLIT_DIR, "history.png"), dpi=150)
    plt.close()
    log("SWARAGALU 60:40", f"History plot saved.")


def plot_pr_curve(y_test, y_proba, present, names):
    kannada_fig_setup()
    y_bin       = label_binarize(y_test, classes=list(present))
    proba_slice = y_proba[:, present]
    plt.figure(figsize=(8, 6))
    prec_m, rec_m, _ = precision_recall_curve(y_bin.ravel(), proba_slice.ravel())
    ap = average_precision_score(y_bin, proba_slice, average="micro")
    plt.plot(rec_m, prec_m, lw=2.5, color="#1565c0",
             label=f"Micro-avg AP={ap:.3f}")
    cmap = plt.cm.tab10
    for idx, (cls_i, name) in enumerate(zip(present[:8], names[:8])):
        if y_bin.shape[1] > idx:
            p, r, _ = precision_recall_curve(y_bin[:, idx], proba_slice[:, idx])
            ap_c = average_precision_score(y_bin[:, idx], proba_slice[:, idx])
            plt.plot(r, p, lw=1.2, alpha=0.7, color=cmap(idx),
                     label=f"{name} AP={ap_c:.2f}")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Swaragalu PR Curve (60:40)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SPLIT_DIR, "pr_curve.png"), dpi=200)
    plt.close()
    log("SWARAGALU 60:40", "PR curve saved.")


def plot_per_class_metrics(y_test, y_pred, present, names):
    kannada_fig_setup()
    precs = precision_score(y_test, y_pred, labels=list(present), average=None, zero_division=0)
    recs  = recall_score(y_test, y_pred,    labels=list(present), average=None, zero_division=0)
    f1s   = f1_score(y_test, y_pred,        labels=list(present), average=None, zero_division=0)
    x = np.arange(len(names)); w = 0.25
    fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.6), 5))
    ax.bar(x - w, precs, w, label="Precision", color="#1565c0", alpha=0.85)
    ax.bar(x,     recs,  w, label="Recall",    color="#2e7d32", alpha=0.85)
    ax.bar(x + w, f1s,   w, label="F1",        color="#e65100", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, fontsize=9)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
    ax.set_title("Swaragalu — Per-class Metrics (60:40)", fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SPLIT_DIR, "per_class_metrics.png"), dpi=200)
    plt.close()


def plot_regression_metrics(y_test, y_pred):
    kannada_fig_setup()
    r2  = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["R²", "MSE", "MAE"], [r2, mse, mae],
                  color=["#1565c0", "#c62828", "#2e7d32"], alpha=0.85, width=0.5)
    for bar, val in zip(bars, [r2, mse, mae]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10)
    ax.set_title("Swaragalu — R², MSE, MAE (60:40)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Value"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SPLIT_DIR, "regression_metrics.png"), dpi=200)
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 55)
    print("  Swaragalu BiLSTM — 60:40 Split Evaluation")
    print("=" * 55 + "\n")

    # 1 — Load dataset
    log("SWARAGALU 60:40", "Loading Swaragalu dataset...")
    X, y, _ = build_swaragalu_dataset()

    # 2 — Split 60:40 with 15% val from train
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=TEST_RATIO, stratify=y, random_state=RANDOM_SEED
    )
    val_frac = 0.15 / (1.0 - TEST_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_frac,
        stratify=y_tv, random_state=RANDOM_SEED
    )
    log("SWARAGALU 60:40",
        f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 3 — One-hot encode
    lb = LabelBinarizer()
    lb.fit(np.arange(NUM_SWARAGALU_CLASSES))
    y_train_oh = lb.transform(y_train)
    y_val_oh   = lb.transform(y_val)

    # 4 — Class weights
    present_train = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present_train, y=y_train)
    cw = {i: 1.0 for i in range(NUM_SWARAGALU_CLASSES)}
    for c, w in zip(present_train, weights):
        cw[c] = w

    # 5 — Build model
    model = build_model()
    model.summary()

    # 6 — Callbacks
    model_path = os.path.join(SPLIT_DIR, "best_model.h5")
    cbs = [
        callbacks.ModelCheckpoint(model_path, monitor="val_accuracy",
                                  save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=20,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4,
                                    patience=8, min_lr=1e-7, verbose=1),
    ]

    # 7 — Train
    log("SWARAGALU 60:40", f"Training for up to {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        class_weight=cw,
        verbose=1,
    )

    # 8 — Plot history
    plot_history(history)

    # 9 — Predict
    y_proba = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred  = np.argmax(y_proba, axis=1)

    present_test  = np.unique(y_test)
    present_names = [SWARAGALU_LABELS[i] for i in present_test]

    # 10 — Metrics
    top1 = accuracy_score(y_test, y_pred)
    y_remap = np.searchsorted(present_test, y_test)
    top5 = top_k_accuracy_score(y_remap, y_proba[:, present_test],
                                k=min(5, len(present_test)))
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_test,  y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_test,    y_pred, average="macro", zero_division=0)
    r2   = r2_score(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)

    print("\n" + "=" * 50)
    print(f"  Swaragalu 60:40 — Results")
    print(f"  Top-1     : {top1 * 100:.2f}%")
    print(f"  Top-5     : {top5 * 100:.2f}%")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(f"  R²        : {r2:.4f}")
    print(f"  MSE       : {mse:.4f}")
    print(f"  MAE       : {mae:.4f}")
    print("=" * 50 + "\n")
    print(classification_report(y_test, y_pred,
                                 labels=list(present_test),
                                 target_names=present_names,
                                 zero_division=0))

    # 11 — Confusion matrices
    cm = confusion_matrix(y_test, y_pred, labels=list(present_test))
    save_confusion_matrix(cm, present_names,
                          "Swaragalu BiLSTM 60:40",
                          os.path.join(SPLIT_DIR, "confusion.png"),
                          normalised=False)
    save_confusion_matrix(cm, present_names,
                          "Swaragalu BiLSTM 60:40",
                          os.path.join(SPLIT_DIR, "confusion_norm.png"),
                          normalised=True)

    # 12 — Plots
    plot_pr_curve(y_test, y_proba, present_test, present_names)
    plot_per_class_metrics(y_test, y_pred, present_test, present_names)
    plot_regression_metrics(y_test, y_pred)

    # 13 — Results table PNG
    df = pd.DataFrame([{
        "Split":      "60:40",
        "Top-1 (%)":  f"{top1*100:.2f}",
        "Top-5 (%)":  f"{top5*100:.2f}",
        "Precision":  f"{prec:.4f}",
        "Recall":     f"{rec:.4f}",
        "F1":         f"{f1:.4f}",
        "R²":         f"{r2:.4f}",
        "MSE":        f"{mse:.4f}",
        "MAE":        f"{mae:.4f}",
    }])
    save_results_table(df,
                       os.path.join(SPLIT_DIR, "results_table.png"),
                       "Swaragalu BiLSTM — 60:40 Results")

    # 14 — JSON
    result = {
        "tag": "Swaragalu", "split": "60:40",
        "top1": round(top1, 6), "top5": round(top5, 6),
        "precision": round(prec, 6), "recall": round(rec, 6),
        "f1": round(f1, 6),
        "r2": round(r2, 6), "mse": round(mse, 6), "mae": round(mae, 6),
        "train_size": len(X_train), "val_size": len(X_val),
        "test_size": len(X_test),
    }
    with open(os.path.join(SPLIT_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n  All results saved to: {SPLIT_DIR}")
    print("  Done!\n")


if __name__ == "__main__":
    main()
