"""
train_vyanjanagalu_bilstm.py
============================
Train BiLSTM model for Vyanjanagalu (Consonants — 34 classes).

Architecture:
  Input (T=20, F=186) → Masking → BiLSTM(128) → Dropout
  → BiLSTM(64) → Dropout → Dense(256, LeakyReLU) → BN → Dropout
  → Dense(128, LeakyReLU) → BN → Dropout
  → Dense(64, LeakyReLU) → Dropout → Dense(34, Softmax)

Optimizer : RMSprop (rho=0.9, lr=0.001)
Loss      : CategoricalCrossentropy (label_smoothing=0.1)

Usage:
    python train_vyanjanagalu_bilstm.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, top_k_accuracy_score,
)

from config import (
    NUM_VYANJANAGALU_CLASSES, VYANJANAGALU_LABELS,
    FEATURE_SIZE, SEQUENCE_LENGTH,
    VYANJANAGALU_MODEL, VYANJANAGALU_LABELS_PATH,
    MODEL_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    RANDOM_SEED, VYANJANAGALU_INDEX_TO_LABEL,
)
from dataset import build_vyanjanagalu_dataset
from utils import save_label_map, log, save_confusion_matrix, kannada_fig_setup

kannada_fig_setup()

HISTORY_PLOT   = os.path.join(MODEL_DIR, "vyanjanagalu_train_history.png")
CONFUSION_PLOT = os.path.join(MODEL_DIR, "vyanjanagalu_train_confusion.png")
CONFUSION_NORM = os.path.join(MODEL_DIR, "vyanjanagalu_train_confusion_norm.png")


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model():
    inp = layers.Input(shape=(SEQUENCE_LENGTH, FEATURE_SIZE),
                       name="vyanjanagalu_input")
    x   = layers.Masking(mask_value=0.0)(inp)

    # Bidirectional LSTM layers
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True,
                    kernel_regularizer=regularizers.l2(1e-5)),
        name="bilstm_1"
    )(x)
    x = layers.Dropout(0.35)(x)

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False,
                    kernel_regularizer=regularizers.l2(1e-5)),
        name="bilstm_2"
    )(x)
    x = layers.Dropout(0.30)(x)

    # Wider dense head for 34 classes
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-5))(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)

    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-5))(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-5))(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.20)(x)

    out = layers.Dense(NUM_VYANJANAGALU_CLASSES, activation="softmax",
                       name="vyanjanagalu_output")(x)

    model = models.Model(inp, out, name="Vyanjanagalu_BiLSTM")
    model.compile(
        optimizer=tf.keras.optimizers.RMSprop(
            learning_rate=LEARNING_RATE, rho=0.9, clipnorm=1.0
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    print("\n" + "=" * 64)
    print("  Vyanjanagalu BiLSTM Training  (34 classes | 20 frames × 186)")
    print("  Optimizer: RMSprop | Activation: LeakyReLU | Label Smoothing")
    print("=" * 64 + "\n")

    os.makedirs(MODEL_DIR, exist_ok=True)

    log("VYANJANAGALU", "Loading dataset...")
    X, y, _ = build_vyanjanagalu_dataset()

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.15 / 0.85,
        stratify=y_tv, random_state=RANDOM_SEED
    )
    log("VYANJANAGALU",
        f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    lb = LabelBinarizer()
    lb.fit(np.arange(NUM_VYANJANAGALU_CLASSES))
    y_train_oh = lb.transform(y_train)
    y_val_oh   = lb.transform(y_val)

    present = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present, y=y_train)
    class_weights = {i: 1.0 for i in range(NUM_VYANJANAGALU_CLASSES)}
    for c, w in zip(present, weights):
        class_weights[c] = w

    model = build_model()
    model.summary()

    cbs = [
        callbacks.ModelCheckpoint(
            VYANJANAGALU_MODEL, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        callbacks.EarlyStopping(
            monitor="val_loss", patience=20,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.4,
            patience=8, min_lr=1e-7, verbose=1
        ),
    ]

    log("VYANJANAGALU", f"Training for up to {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        class_weight=class_weights,
        verbose=1,
    )

    save_label_map(VYANJANAGALU_INDEX_TO_LABEL, VYANJANAGALU_LABELS_PATH)
    _plot_history(history)
    _evaluate(model, X_test, y_test)

    print("\n" + "=" * 64)
    log("VYANJANAGALU", f"Model saved → '{VYANJANAGALU_MODEL}'")
    log("VYANJANAGALU", "Done! Run random_split_eval_bilstm.py next.")
    print("=" * 64 + "\n")


def _plot_history(history):
    kannada_fig_setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"],     label="Train", lw=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   lw=2, ls="--")
    axes[0].set_title("Vyanjanagalu BiLSTM — Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.4)

    axes[1].plot(history.history["loss"],     label="Train", lw=2)
    axes[1].plot(history.history["val_loss"], label="Val",   lw=2, ls="--")
    axes[1].set_title("Vyanjanagalu BiLSTM — Loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig(HISTORY_PLOT, dpi=150, bbox_inches="tight")
    plt.close()
    log("VYANJANAGALU", f"History plot → '{HISTORY_PLOT}'")


def _evaluate(model, X_test, y_test):
    y_proba = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred  = np.argmax(y_proba, axis=1)
    top1    = accuracy_score(y_test, y_pred)
    present = np.unique(y_test)
    y_test_remap  = np.searchsorted(present, y_test)
    y_proba_slice = y_proba[:, present]
    top5 = top_k_accuracy_score(y_test_remap, y_proba_slice,
                                k=min(5, len(present)))

    print("\n" + "=" * 50)
    print(f"  Vyanjanagalu Top-1 : {top1 * 100:.2f}%")
    print(f"  Vyanjanagalu Top-5 : {top5 * 100:.2f}%")
    print("=" * 50 + "\n")

    present_names = [VYANJANAGALU_LABELS[i] for i in present]
    print(classification_report(y_test, y_pred,
                                 labels=list(present),
                                 target_names=present_names,
                                 zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=list(present))
    save_confusion_matrix(cm, present_names,
                          "Vyanjanagalu BiLSTM", CONFUSION_PLOT, normalised=False)
    save_confusion_matrix(cm, present_names,
                          "Vyanjanagalu BiLSTM", CONFUSION_NORM, normalised=True)


if __name__ == "__main__":
    train()
