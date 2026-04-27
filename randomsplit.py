"""
random_split_eval_bilstm.py
============================
Random-split evaluation (70:30 / 80:20 / 60:40) for both
Swaragalu (vowels) and Vyanjanagalu (consonants) BiLSTM models.

Outputs per split × per dataset:
  - Top-1 / Top-5 accuracy
  - Precision, Recall, F1 (macro)
  - R², MSE, MAE
  - Confusion matrix (raw + normalised PNG)
  - PR curve PNG
  - Training history PNG  (re-trains for each split)
  - Results table PNG
  - JSON report

All saved under:  models/bilstm_results/random_split/

Usage:
    python random_split_eval_bilstm.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
    NUM_VYANJANAGALU_CLASSES, VYANJANAGALU_LABELS,
    FEATURE_SIZE, SEQUENCE_LENGTH,
    MODEL_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE, RANDOM_SEED,
    SPLIT_RATIOS,
)
from dataset import build_swaragalu_dataset, build_vyanjanagalu_dataset
from utils import (
    log, kannada_fig_setup,
    save_confusion_matrix, save_results_table,
)

kannada_fig_setup()

RESULTS_DIR = os.path.join(MODEL_DIR, "random_split")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Model builders ────────────────────────────────────────────────────────────

def build_swaragalu_model():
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


def build_vyanjanagalu_model():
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


# ── Per-split evaluation ──────────────────────────────────────────────────────

def run_split(X, y, num_classes, labels, tag, prefix,
              train_ratio, test_ratio, model_builder):
    """
    Train from scratch for one split and compute all metrics.
    Returns a dict of metrics.
    """
    split_tag = f"{int(train_ratio*100)}_{int(test_ratio*100)}"
    split_dir = os.path.join(RESULTS_DIR, tag.lower(), split_tag)
    os.makedirs(split_dir, exist_ok=True)

    log(tag, f"=== Split {int(train_ratio*100)}:{int(test_ratio*100)} ===")

    # ── Split ─────────────────────────────────────────────────────────────────
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=RANDOM_SEED
    )
    val_frac = 0.15 / (1.0 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_frac,
        stratify=y_tv, random_state=RANDOM_SEED
    )
    log(tag, f"Train:{len(X_train)} Val:{len(X_val)} Test:{len(X_test)}")

    # One-hot encode
    lb = LabelBinarizer()
    lb.fit(np.arange(num_classes))
    y_train_oh = lb.transform(y_train)
    y_val_oh   = lb.transform(y_val)

    # Class weights
    present = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present, y=y_train)
    cw = {i: 1.0 for i in range(num_classes)}
    for c, w in zip(present, weights):
        cw[c] = w

    # ── Train ─────────────────────────────────────────────────────────────────
    model = model_builder()

    model_path = os.path.join(split_dir, "best_model.h5")

    cbs = [
       callbacks.ModelCheckpoint(
    model_path,
    monitor="val_accuracy",
    save_best_only=True,
    save_weights_only=True,   # ⭐ IMPORTANT FIX
    verbose=1
),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            restore_best_weights=True,
            verbose=0
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.4,
            patience=8,
            min_lr=1e-7,
            verbose=0
        ),
    ]

    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        class_weight=cw,
        verbose=0,
    )

    # ── Training history plot ─────────────────────────────────────────────────
    kannada_fig_setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"],     label="Train", lw=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   lw=2, ls="--")
    axes[0].set_title(f"{tag} — Accuracy ({int(train_ratio*100)}:{int(test_ratio*100)})")
    axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].plot(history.history["loss"],     label="Train", lw=2)
    axes[1].plot(history.history["val_loss"], label="Val",   lw=2, ls="--")
    axes[1].set_title(f"{tag} — Loss ({int(train_ratio*100)}:{int(test_ratio*100)})")
    axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(split_dir, "history.png"), dpi=150)
    plt.close()

    # ── Predictions ───────────────────────────────────────────────────────────
    y_proba = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred  = np.argmax(y_proba, axis=1)

    present_test = np.unique(y_test)
    present_names = [labels[i] for i in present_test]

    # ── Core metrics ──────────────────────────────────────────────────────────
    top1 = accuracy_score(y_test, y_pred)
    y_remap = np.searchsorted(present_test, y_test)
    top5 = top_k_accuracy_score(y_remap, y_proba[:, present_test],
                                k=min(5, len(present_test)))
    prec  = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec   = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1    = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # ── R², MSE, MAE (treat class indices as "regression" target) ─────────────
    r2  = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    log(tag, f"  Top-1={top1*100:.2f}%  Top-5={top5*100:.2f}%  "
             f"F1={f1*100:.2f}%  R²={r2:.4f}  MSE={mse:.4f}  MAE={mae:.4f}")

    # ── Confusion matrices ────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred, labels=list(present_test))
    save_confusion_matrix(
        cm, present_names,
        f"{tag} {int(train_ratio*100)}:{int(test_ratio*100)}",
        os.path.join(split_dir, "confusion.png"), normalised=False
    )
    save_confusion_matrix(
        cm, present_names,
        f"{tag} {int(train_ratio*100)}:{int(test_ratio*100)}",
        os.path.join(split_dir, "confusion_norm.png"), normalised=True
    )

    # ── PR curve ──────────────────────────────────────────────────────────────
    _plot_pr_curve(y_test, y_proba, present_test, present_names,
                   os.path.join(split_dir, "pr_curve.png"),
                   f"{tag} PR Curve ({int(train_ratio*100)}:{int(test_ratio*100)})")

    # ── Additional graphs ─────────────────────────────────────────────────────
    _plot_per_class_metrics(y_test, y_pred, present_test, present_names,
                            os.path.join(split_dir, "per_class_metrics.png"),
                            f"{tag} Per-class Metrics")

    _plot_regression_metrics(y_test, y_pred,
                             os.path.join(split_dir, "regression_metrics.png"),
                             f"{tag} R², MSE, MAE")

    # ── Per-class report ──────────────────────────────────────────────────────
    report = classification_report(
        y_test, y_pred,
        labels=list(present_test),
        target_names=present_names,
        zero_division=0, output_dict=True
    )
    print(classification_report(
        y_test, y_pred,
        labels=list(present_test),
        target_names=present_names,
        zero_division=0
    ))

    # ── Save JSON ─────────────────────────────────────────────────────────────
    result = {
        "tag": tag, "split": f"{int(train_ratio*100)}:{int(test_ratio*100)}",
        "top1": round(top1, 6), "top5": round(top5, 6),
        "precision": round(prec, 6), "recall": round(rec, 6),
        "f1": round(f1, 6),
        "r2": round(r2, 6), "mse": round(mse, 6), "mae": round(mae, 6),
        "train_size": len(X_train), "val_size": len(X_val),
        "test_size": len(X_test),
        "per_class": report,
    }
    with open(os.path.join(split_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


# ── Plotting helpers ──────────────────────────────────────────────────────────

def _plot_pr_curve(y_test, y_proba, present, names, path, title):
    kannada_fig_setup()
    y_bin = label_binarize(y_test, classes=list(present))
    proba_slice = y_proba[:, present]

    plt.figure(figsize=(8, 6))
    # Micro-average
    prec, rec, _ = precision_recall_curve(y_bin.ravel(), proba_slice.ravel())
    ap = average_precision_score(y_bin, proba_slice, average="micro")
    plt.plot(rec, prec, lw=2.5, color="#1565c0",
             label=f"Micro-avg AP={ap:.3f}")

    # Per-class curves (max 8 for readability)
    cmap = plt.cm.tab10
    for idx, (cls_i, name) in enumerate(zip(present[:8], names[:8])):
        if y_bin.shape[1] > idx:
            p, r, _ = precision_recall_curve(y_bin[:, idx], proba_slice[:, idx])
            ap_c = average_precision_score(y_bin[:, idx], proba_slice[:, idx])
            plt.plot(r, p, lw=1.2, alpha=0.7, color=cmap(idx),
                     label=f"{name} AP={ap_c:.2f}")

    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    log("EVAL", f"PR curve → '{path}'")


def _plot_per_class_metrics(y_test, y_pred, present, names, path, title):
    kannada_fig_setup()
    precs = precision_score(y_test, y_pred, labels=list(present),
                            average=None, zero_division=0)
    recs  = recall_score(y_test, y_pred, labels=list(present),
                         average=None, zero_division=0)
    f1s   = f1_score(y_test, y_pred, labels=list(present),
                     average=None, zero_division=0)

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.6), 5))
    ax.bar(x - w, precs, w, label="Precision", color="#1565c0", alpha=0.85)
    ax.bar(x,     recs,  w, label="Recall",    color="#2e7d32", alpha=0.85)
    ax.bar(x + w, f1s,   w, label="F1",        color="#e65100", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, fontsize=9)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def _plot_regression_metrics(y_test, y_pred, path, title):
    kannada_fig_setup()
    r2  = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    names  = ["R²", "MSE", "MAE"]
    values = [r2, mse, mae]
    colors = ["#1565c0", "#c62828", "#2e7d32"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Value")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


# ── Summary table ─────────────────────────────────────────────────────────────

def save_summary_table(results, tag):
    rows = []
    for r in results:
        rows.append({
            "Split": r["split"],
            "Top-1 (%)": f"{r['top1']*100:.2f}",
            "Top-5 (%)": f"{r['top5']*100:.2f}",
            "Precision": f"{r['precision']:.4f}",
            "Recall":    f"{r['recall']:.4f}",
            "F1":        f"{r['f1']:.4f}",
            "R²":        f"{r['r2']:.4f}",
            "MSE":       f"{r['mse']:.4f}",
            "MAE":       f"{r['mae']:.4f}",
        })
    df = pd.DataFrame(rows)
    tag_dir = os.path.join(RESULTS_DIR, tag.lower())
    os.makedirs(tag_dir, exist_ok=True)
    path_png  = os.path.join(tag_dir, "summary_table.png")
    path_json = os.path.join(tag_dir, "summary.json")
    save_results_table(df, path_png,
                       f"{tag} — Random Split Summary")
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    log("EVAL", f"Summary table → '{path_png}'")
    print(df.to_string(index=False))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 65)
    print("  Random Split Evaluation — Swaragalu + Vyanjanagalu BiLSTM")
    print("  Splits: 70:30 | 80:20 | 60:40")
    print("=" * 65 + "\n")

    # ── Swaragalu ─────────────────────────────────────────────────────────────
    log("EVAL", "Loading Swaragalu dataset...")
    X_sw, y_sw, _ = build_swaragalu_dataset()

    sw_results = []
    for train_r, test_r in SPLIT_RATIOS:
        r = run_split(
            X_sw, y_sw,
            NUM_SWARAGALU_CLASSES, SWARAGALU_LABELS,
            "Swaragalu", "swaragalu",
            train_r, test_r,
            build_swaragalu_model,
        )
        sw_results.append(r)

    save_summary_table(sw_results, "Swaragalu")

    # ── Vyanjanagalu ──────────────────────────────────────────────────────────
    log("EVAL", "Loading Vyanjanagalu dataset...")
    X_vy, y_vy, _ = build_vyanjanagalu_dataset()

    vy_results = []
    for train_r, test_r in SPLIT_RATIOS:
        r = run_split(
            X_vy, y_vy,
            NUM_VYANJANAGALU_CLASSES, VYANJANAGALU_LABELS,
            "Vyanjanagalu", "vyanjanagalu",
            train_r, test_r,
            build_vyanjanagalu_model,
        )
        vy_results.append(r)

    save_summary_table(vy_results, "Vyanjanagalu")

    print("\n" + "=" * 65)
    print("  Random Split Evaluation Complete!")
    print(f"  Results saved to: {RESULTS_DIR}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
