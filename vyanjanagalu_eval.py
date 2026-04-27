"""
vyanjanagalu_eval.py
=====================
Random Split Evaluation — Vyanjanagalu (Consonants) ONLY
Runs all 3 splits: 70:30 | 80:20 | 60:40

Outputs saved to:
  models/bilstm_results/random_split/vyanjanagalu/70_30/
  models/bilstm_results/random_split/vyanjanagalu/80_20/
  models/bilstm_results/random_split/vyanjanagalu/60_40/

Usage:
    python vyanjanagalu_eval.py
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
    NUM_VYANJANAGALU_CLASSES, VYANJANAGALU_LABELS,
    FEATURE_SIZE, SEQUENCE_LENGTH,
    MODEL_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE, RANDOM_SEED,
    SPLIT_RATIOS,
)
from dataset import build_vyanjanagalu_dataset
from utils import (
    log, kannada_fig_setup,
    save_confusion_matrix, save_results_table,
)

kannada_fig_setup()

RESULTS_DIR = os.path.join(MODEL_DIR, "random_split", "vyanjanagalu")
os.makedirs(RESULTS_DIR, exist_ok=True)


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
    x   = layers.Dense(256)(x);  x = layers.LeakyReLU(0.1)(x)
    x   = layers.BatchNormalization()(x);  x = layers.Dropout(0.35)(x)
    x   = layers.Dense(128)(x);  x = layers.LeakyReLU(0.1)(x)
    x   = layers.BatchNormalization()(x);  x = layers.Dropout(0.30)(x)
    x   = layers.Dense(64)(x);   x = layers.LeakyReLU(0.1)(x)
    x   = layers.Dropout(0.20)(x)
    out = layers.Dense(NUM_VYANJANAGALU_CLASSES, activation="softmax")(x)
    m   = models.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.RMSprop(
            learning_rate=LEARNING_RATE, rho=0.9, clipnorm=1.0),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"])
    return m


# ── Plotting helpers ───────────────────────────────────────────────────────────

def plot_history(history, split_label, split_dir):
    kannada_fig_setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"],     label="Train", lw=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   lw=2, ls="--")
    axes[0].set_title(f"Vyanjanagalu BiLSTM — Accuracy ({split_label})")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].plot(history.history["loss"],     label="Train", lw=2)
    axes[1].plot(history.history["val_loss"], label="Val",   lw=2, ls="--")
    axes[1].set_title(f"Vyanjanagalu BiLSTM — Loss ({split_label})")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(split_dir, "history.png"), dpi=150)
    plt.close()
    log("VYANJANAGALU", f"History saved for {split_label}")


def plot_pr_curve(y_test, y_proba, present, names, split_label, split_dir):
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
    plt.title(f"Vyanjanagalu PR Curve ({split_label})",
              fontsize=13, fontweight="bold")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(split_dir, "pr_curve.png"), dpi=200)
    plt.close()


def plot_per_class_metrics(y_test, y_pred, present, names, split_label, split_dir):
    kannada_fig_setup()
    precs = precision_score(y_test, y_pred, labels=list(present), average=None, zero_division=0)
    recs  = recall_score(y_test, y_pred,    labels=list(present), average=None, zero_division=0)
    f1s   = f1_score(y_test, y_pred,        labels=list(present), average=None, zero_division=0)
    x = np.arange(len(names)); w = 0.25
    fig, ax = plt.subplots(figsize=(max(12, len(names) * 0.65), 5))
    ax.bar(x - w, precs, w, label="Precision", color="#1565c0", alpha=0.85)
    ax.bar(x,     recs,  w, label="Recall",    color="#2e7d32", alpha=0.85)
    ax.bar(x + w, f1s,   w, label="F1",        color="#e65100", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, fontsize=8)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
    ax.set_title(f"Vyanjanagalu — Per-class Metrics ({split_label})",
                 fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(split_dir, "per_class_metrics.png"), dpi=200)
    plt.close()


def plot_regression_metrics(y_test, y_pred, split_label, split_dir):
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
    ax.set_title(f"Vyanjanagalu — R², MSE, MAE ({split_label})",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Value"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(split_dir, "regression_metrics.png"), dpi=200)
    plt.close()


# ── Per-split runner ──────────────────────────────────────────────────────────

def run_split(X, y, train_ratio, test_ratio):
    split_label = f"{int(train_ratio*100)}:{int(test_ratio*100)}"
    split_tag   = f"{int(train_ratio*100)}_{int(test_ratio*100)}"
    split_dir   = os.path.join(RESULTS_DIR, split_tag)
    os.makedirs(split_dir, exist_ok=True)

    print("\n" + "=" * 55)
    print(f"  Vyanjanagalu BiLSTM — {split_label} Split")
    print("=" * 55)

    # Split
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=RANDOM_SEED
    )
    val_frac = 0.15 / (1.0 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_frac,
        stratify=y_tv, random_state=RANDOM_SEED
    )
    log("VYANJANAGALU",
        f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # One-hot encode
    lb = LabelBinarizer()
    lb.fit(np.arange(NUM_VYANJANAGALU_CLASSES))
    y_train_oh = lb.transform(y_train)
    y_val_oh   = lb.transform(y_val)

    # Class weights
    present_train = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present_train, y=y_train)
    cw = {i: 1.0 for i in range(NUM_VYANJANAGALU_CLASSES)}
    for c, w in zip(present_train, weights):
        cw[c] = w

    # Build & train
    model = build_model()
    model.summary()

    model_path = os.path.join(split_dir, "best_model.h5")
    cbs = [
        callbacks.ModelCheckpoint(model_path, monitor="val_accuracy",
                                  save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=20,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4,
                                    patience=8, min_lr=1e-7, verbose=1),
    ]

    log("VYANJANAGALU", f"Training {split_label} for up to {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        class_weight=cw,
        verbose=1,
    )

    plot_history(history, split_label, split_dir)

    # Predict
    y_proba = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred  = np.argmax(y_proba, axis=1)

    present_test  = np.unique(y_test)
    present_names = [VYANJANAGALU_LABELS[i] for i in present_test]

    # Metrics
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
    print(f"  Vyanjanagalu {split_label} — Results")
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

    # Confusion matrices
    cm = confusion_matrix(y_test, y_pred, labels=list(present_test))
    save_confusion_matrix(cm, present_names,
                          f"Vyanjanagalu BiLSTM {split_label}",
                          os.path.join(split_dir, "confusion.png"),
                          normalised=False)
    save_confusion_matrix(cm, present_names,
                          f"Vyanjanagalu BiLSTM {split_label}",
                          os.path.join(split_dir, "confusion_norm.png"),
                          normalised=True)

    # All graphs
    plot_pr_curve(y_test, y_proba, present_test, present_names, split_label, split_dir)
    plot_per_class_metrics(y_test, y_pred, present_test, present_names, split_label, split_dir)
    plot_regression_metrics(y_test, y_pred, split_label, split_dir)

    # Results table PNG
    df = pd.DataFrame([{
        "Split":      split_label,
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
                       os.path.join(split_dir, "results_table.png"),
                       f"Vyanjanagalu BiLSTM — {split_label} Results")

    # JSON
    result = {
        "tag": "Vyanjanagalu", "split": split_label,
        "top1": round(top1, 6), "top5": round(top5, 6),
        "precision": round(prec, 6), "recall": round(rec, 6),
        "f1": round(f1, 6),
        "r2": round(r2, 6), "mse": round(mse, 6), "mae": round(mae, 6),
        "train_size": len(X_train), "val_size": len(X_val),
        "test_size": len(X_test),
    }
    with open(os.path.join(split_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    log("VYANJANAGALU", f"{split_label} results saved to: {split_dir}")
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  Vyanjanagalu BiLSTM — Full Evaluation (70:30 | 80:20 | 60:40)")
    print("=" * 60 + "\n")

    log("VYANJANAGALU", "Loading Vyanjanagalu dataset...")
    X, y, _ = build_vyanjanagalu_dataset()

    all_results = []
    for train_r, test_r in SPLIT_RATIOS:
        r = run_split(X, y, train_r, test_r)
        all_results.append(r)

    # Summary table across all 3 splits
    rows = [{
        "Split":      r["split"],
        "Top-1 (%)":  f"{r['top1']*100:.2f}",
        "Top-5 (%)":  f"{r['top5']*100:.2f}",
        "Precision":  f"{r['precision']:.4f}",
        "Recall":     f"{r['recall']:.4f}",
        "F1":         f"{r['f1']:.4f}",
        "R²":         f"{r['r2']:.4f}",
        "MSE":        f"{r['mse']:.4f}",
        "MAE":        f"{r['mae']:.4f}",
    } for r in all_results]

    df = pd.DataFrame(rows)
    save_results_table(df,
                       os.path.join(RESULTS_DIR, "summary_table.png"),
                       "Vyanjanagalu BiLSTM — All Splits Summary")

    with open(os.path.join(RESULTS_DIR, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("  Vyanjanagalu Evaluation Complete!")
    print(df.to_string(index=False))
    print(f"\n  Results saved to: {RESULTS_DIR}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
