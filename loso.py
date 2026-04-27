"""
loso_eval_bilstm.py
====================
Leave-One-Subject-Out (LOSO) evaluation for Swaragalu (ds_vow).

For each subject P:
  • Train on all other subjects
  • Test on P
  • Handle missing classes gracefully (some subjects lack 3-4 letters)

Outputs:
  - Per-subject accuracy, precision, recall, F1
  - Average across all subjects
  - Top-1 / Top-5 accuracy
  - Confusion matrix (raw + normalised) per subject + aggregate
  - PR curve per subject + aggregate
  - Training history per fold
  - All results table PNG + JSON
  - R², MSE, MAE

Saved under:  models/bilstm_results/loso/

Usage:
    python loso_eval_bilstm.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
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
from dataset import build_loso_dataset
from utils import (
    log, kannada_fig_setup,
    save_confusion_matrix, save_results_table,
)

kannada_fig_setup()

LOSO_DIR = os.path.join(MODEL_DIR, "loso")
os.makedirs(LOSO_DIR, exist_ok=True)


# ── LOSO model (same architecture as swaragalu training) ─────────────────────

def build_loso_model(num_classes: int):
    """
    Build a BiLSTM model for given number of output classes.
    num_classes may be < 13 if some classes are absent for this fold.
    """
    inp = layers.Input(shape=(SEQUENCE_LENGTH, FEATURE_SIZE))
    x   = layers.Masking(mask_value=0.0)(inp)
    x   = layers.Bidirectional(
            layers.LSTM(128, return_sequences=True,
                        kernel_regularizer=regularizers.l2(1e-5)))(x)
    x   = layers.Dropout(0.35)(x)
    x   = layers.Bidirectional(
            layers.LSTM(64,
                        kernel_regularizer=regularizers.l2(1e-5)))(x)
    x   = layers.Dropout(0.30)(x)
    x   = layers.Dense(128)(x);  x = layers.LeakyReLU(0.1)(x)
    x   = layers.BatchNormalization()(x);  x = layers.Dropout(0.30)(x)
    x   = layers.Dense(64)(x);   x = layers.LeakyReLU(0.1)(x)
    x   = layers.BatchNormalization()(x);  x = layers.Dropout(0.25)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    m   = models.Model(inp, out)
    m.compile(
        optimizer=tf.keras.optimizers.RMSprop(
            learning_rate=LEARNING_RATE, rho=0.9, clipnorm=1.0),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"])
    return m


# ── Convert flat features → sequences ────────────────────────────────────────

def features_to_sequences(X_flat: np.ndarray) -> np.ndarray:
    """
    Convert (N, FEATURE_SIZE) flat features into (N, T, FEATURE_SIZE)
    sequences by repeating each feature SEQUENCE_LENGTH times with micro-jitter.
    """
    N, F = X_flat.shape
    T = SEQUENCE_LENGTH
    seqs = np.zeros((N, T, F), dtype=np.float32)
    for i in range(N):
        base = X_flat[i]
        for t in range(T):
            seqs[i, t] = base + np.random.normal(0, 0.002, F).astype(np.float32)
    return seqs


# ── Per-subject LOSO fold ─────────────────────────────────────────────────────

def run_loso_fold(X_flat, y, persons, test_person):
    """
    Train on all subjects except test_person; test on test_person.
    Handles missing classes in test subject gracefully.

    Returns dict of metrics.
    """
    fold_dir = os.path.join(LOSO_DIR, test_person)
    os.makedirs(fold_dir, exist_ok=True)

    # Boolean masks
    train_mask = persons != test_person
    test_mask  = persons == test_person

    X_tr_flat, y_tr_all = X_flat[train_mask], y[train_mask]
    X_te_flat, y_te_all = X_flat[test_mask],  y[test_mask]

    if len(X_te_flat) == 0:
        log("LOSO", f"  [{test_person}] No test samples — skipping")
        return None

    # ── Find classes common to both train and test ────────────────────────────
    train_classes = set(np.unique(y_tr_all))
    test_classes  = set(np.unique(y_te_all))
    common_classes = sorted(train_classes & test_classes)

    if len(common_classes) == 0:
        log("LOSO", f"  [{test_person}] No common classes — skipping")
        return None

    log("LOSO", f"  [{test_person}] "
                f"train={len(X_tr_flat)}  test={len(X_te_flat)}  "
                f"common_classes={len(common_classes)}/{NUM_SWARAGALU_CLASSES}")

    # Filter to common classes only
    tr_mask = np.isin(y_tr_all, common_classes)
    te_mask = np.isin(y_te_all, common_classes)
    X_tr_f, y_tr = X_tr_flat[tr_mask], y_tr_all[tr_mask]
    X_te_f, y_te = X_te_flat[te_mask], y_te_all[te_mask]

    # Re-map class indices to 0..N-1 for this fold
    cls_to_new = {c: i for i, c in enumerate(common_classes)}
    y_tr_new = np.array([cls_to_new[c] for c in y_tr], dtype=np.int32)
    y_te_new = np.array([cls_to_new[c] for c in y_te], dtype=np.int32)
    n_classes = len(common_classes)
    label_names = [SWARAGALU_LABELS[i] for i in common_classes]

    # Convert to sequences
    X_tr_seq = features_to_sequences(X_tr_f)
    X_te_seq = features_to_sequences(X_te_f)

    # Validation split from training set
    if len(X_tr_seq) >= 10:
        val_n = max(1, int(len(X_tr_seq) * 0.15))
        X_val_seq = X_tr_seq[-val_n:]
        y_val_new = y_tr_new[-val_n:]
        X_tr_seq  = X_tr_seq[:-val_n]
        y_tr_new  = y_tr_new[:-val_n]
    else:
        X_val_seq, y_val_new = X_tr_seq, y_tr_new

    # One-hot encode
    lb = LabelBinarizer()
    lb.fit(np.arange(n_classes))
    y_tr_oh  = lb.transform(y_tr_new)
    y_val_oh = lb.transform(y_val_new)

    # Class weights
    present = np.unique(y_tr_new)
    weights = compute_class_weight("balanced", classes=present, y=y_tr_new)
    cw = {i: 1.0 for i in range(n_classes)}
    for c, w in zip(present, weights):
        cw[c] = w

    # ── Train ─────────────────────────────────────────────────────────────────
    model = build_loso_model(n_classes)
    model_path = os.path.join(fold_dir, "best.h5")
    cbs = [
        callbacks.ModelCheckpoint(model_path, monitor="val_accuracy",
                                  save_best_only=True, verbose=0),
        callbacks.EarlyStopping(monitor="val_loss", patience=20,
                                restore_best_weights=True, verbose=0),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4,
                                    patience=8, min_lr=1e-7, verbose=0),
    ]
    history = model.fit(
        X_tr_seq, y_tr_oh,
        validation_data=(X_val_seq, y_val_oh),
        epochs=EPOCHS,
        batch_size=min(BATCH_SIZE, len(X_tr_seq)),
        callbacks=cbs,
        class_weight=cw,
        verbose=0,
    )

    # ── Training history plot ─────────────────────────────────────────────────
    kannada_fig_setup()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],     label="Train", lw=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   lw=2, ls="--")
    axes[0].set_title(f"LOSO {test_person} — Accuracy"); axes[0].legend()
    axes[1].plot(history.history["loss"],     label="Train", lw=2)
    axes[1].plot(history.history["val_loss"], label="Val",   lw=2, ls="--")
    axes[1].set_title(f"LOSO {test_person} — Loss"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fold_dir, "history.png"), dpi=150)
    plt.close()

    # ── Predictions ───────────────────────────────────────────────────────────
    y_proba = model.predict(X_te_seq, batch_size=BATCH_SIZE, verbose=0)
    y_pred  = np.argmax(y_proba, axis=1)

    # ── Metrics ───────────────────────────────────────────────────────────────
    top1 = accuracy_score(y_te_new, y_pred)
    top5 = top_k_accuracy_score(y_te_new, y_proba,
                                k=min(5, n_classes))
    prec = precision_score(y_te_new, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_te_new,  y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_te_new,    y_pred, average="macro", zero_division=0)
    r2   = r2_score(y_te_new, y_pred)
    mse  = mean_squared_error(y_te_new, y_pred)
    mae  = mean_absolute_error(y_te_new, y_pred)

    log("LOSO", f"    Top-1={top1*100:.2f}%  Top-5={top5*100:.2f}%  "
                f"F1={f1*100:.2f}%  R²={r2:.4f}")

    # ── Confusion matrices ────────────────────────────────────────────────────
    cm = confusion_matrix(y_te_new, y_pred)
    save_confusion_matrix(cm, label_names,
                          f"Swaragalu LOSO — {test_person}",
                          os.path.join(fold_dir, "confusion.png"),
                          normalised=False)
    save_confusion_matrix(cm, label_names,
                          f"Swaragalu LOSO — {test_person}",
                          os.path.join(fold_dir, "confusion_norm.png"),
                          normalised=True)

    # ── PR curve ──────────────────────────────────────────────────────────────
    y_bin = label_binarize(y_te_new, classes=list(range(n_classes)))
    prec_arr, rec_arr, _ = precision_recall_curve(y_bin.ravel(), y_proba.ravel())
    ap = average_precision_score(y_bin, y_proba, average="micro")
    plt.figure(figsize=(7, 5))
    plt.plot(rec_arr, prec_arr, lw=2.5, color="#1565c0",
             label=f"Micro-avg AP={ap:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Swaragalu LOSO PR Curve — {test_person}", fontweight="bold")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fold_dir, "pr_curve.png"), dpi=200)
    plt.close()

    # ── Per-class report ──────────────────────────────────────────────────────
    report = classification_report(
        y_te_new, y_pred,
        target_names=label_names,
        zero_division=0, output_dict=True
    )
    print(classification_report(
        y_te_new, y_pred,
        target_names=label_names,
        zero_division=0
    ))

    result = {
        "person": test_person,
        "n_classes": n_classes,
        "common_classes": common_classes,
        "top1": round(top1, 6), "top5": round(top5, 6),
        "precision": round(prec, 6), "recall": round(rec, 6),
        "f1": round(f1, 6),
        "r2": round(r2, 6), "mse": round(mse, 6), "mae": round(mae, 6),
        "train_size": len(X_tr_seq), "test_size": len(X_te_seq),
        "per_class": report,
    }

    with open(os.path.join(fold_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


# ── Aggregate confusion matrix ────────────────────────────────────────────────

def save_aggregate_results(all_results):
    """Save summary table + aggregate metrics across all subjects."""
    rows = []
    for r in all_results:
        rows.append({
            "Subject":      r["person"],
            "Classes":      r["n_classes"],
            "Top-1 (%)":    f"{r['top1']*100:.2f}",
            "Top-5 (%)":    f"{r['top5']*100:.2f}",
            "Precision":    f"{r['precision']:.4f}",
            "Recall":       f"{r['recall']:.4f}",
            "F1":           f"{r['f1']:.4f}",
            "R²":           f"{r['r2']:.4f}",
            "MSE":          f"{r['mse']:.4f}",
            "MAE":          f"{r['mae']:.4f}",
        })

    # Average row
    avg_top1 = np.mean([r["top1"] for r in all_results])
    avg_f1   = np.mean([r["f1"]   for r in all_results])
    avg_r2   = np.mean([r["r2"]   for r in all_results])
    avg_mse  = np.mean([r["mse"]  for r in all_results])
    avg_mae  = np.mean([r["mae"]  for r in all_results])
    avg_top5 = np.mean([r["top5"] for r in all_results])
    avg_prec = np.mean([r["precision"] for r in all_results])
    avg_rec  = np.mean([r["recall"]    for r in all_results])

    rows.append({
        "Subject": "AVERAGE",
        "Classes": "-",
        "Top-1 (%)": f"{avg_top1*100:.2f}",
        "Top-5 (%)": f"{avg_top5*100:.2f}",
        "Precision": f"{avg_prec:.4f}",
        "Recall":    f"{avg_rec:.4f}",
        "F1":        f"{avg_f1:.4f}",
        "R²":        f"{avg_r2:.4f}",
        "MSE":       f"{avg_mse:.4f}",
        "MAE":       f"{avg_mae:.4f}",
    })

    df = pd.DataFrame(rows)

    # PNG table
    save_results_table(df, os.path.join(LOSO_DIR, "loso_summary_table.png"),
                       "Swaragalu LOSO Evaluation — Summary")

    # JSON
    summary = {
        "average_top1": round(avg_top1, 6),
        "average_top5": round(avg_top5, 6),
        "average_f1":   round(avg_f1,   6),
        "average_r2":   round(avg_r2,   6),
        "average_mse":  round(avg_mse,  6),
        "average_mae":  round(avg_mae,  6),
        "per_subject":  all_results,
    }
    with open(os.path.join(LOSO_DIR, "loso_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("  LOSO Summary")
    print(df.to_string(index=False))
    print(f"\n  Average Top-1 : {avg_top1*100:.2f}%")
    print(f"  Average Top-5 : {avg_top5*100:.2f}%")
    print(f"  Average F1    : {avg_f1*100:.2f}%")
    print("=" * 60)

    # Bar chart of per-subject accuracy
    kannada_fig_setup()
    subjects = [r["person"] for r in all_results]
    accs     = [r["top1"] * 100 for r in all_results]
    fig, ax  = plt.subplots(figsize=(max(6, len(subjects) * 1.2), 5))
    bars = ax.bar(subjects, accs, color="#1565c0", alpha=0.85, width=0.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.axhline(avg_top1 * 100, color="red", lw=1.5, ls="--",
               label=f"Avg={avg_top1*100:.1f}%")
    ax.set_ylim(0, 115); ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_xlabel("Subject"); ax.set_title("Swaragalu LOSO — Per-Subject Accuracy",
                                            fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(LOSO_DIR, "loso_accuracy_bar.png"), dpi=200)
    plt.close()
    log("LOSO", f"Accuracy bar chart saved.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  LOSO Evaluation — Swaragalu (Vowels) BiLSTM")
    print("  Dataset: ds_vow  |  One subject held out per fold")
    print("=" * 60 + "\n")

    log("LOSO", "Loading LOSO dataset (ds_vow)...")
    X_flat, y, persons = build_loso_dataset()

    subjects = sorted(set(persons))
    log("LOSO", f"Subjects found: {subjects}")

    all_results = []
    for person in subjects:
        log("LOSO", f"\nFold: leave '{person}' out")
        try:
            result = run_loso_fold(X_flat, y, persons, person)
            if result is not None:
                all_results.append(result)
                log("LOSO", f"  [{person}] Fold complete ✓")
        except Exception as e:
            log("LOSO", f"  [{person}] ERROR: {e} — skipping this fold")
            import traceback
            traceback.print_exc()
            continue

    if len(all_results) == 0:
        log("LOSO", "ERROR: No valid folds completed!")
        return

    save_aggregate_results(all_results)

    print(f"\n  All results saved to: {LOSO_DIR}")
    print("  Done!\n")


if __name__ == "__main__":
    main()
