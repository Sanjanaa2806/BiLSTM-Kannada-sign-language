"""
utils.py
========
Shared utilities — BiLSTM Kannada Sign Language System
"""

import os
import json
import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from config import FONT_PATH, BASE_DIR

# ── Register Kannada font for matplotlib ──────────────────────────────────────
_font_registered = False

def _register_font():
    global _font_registered
    if _font_registered:
        return
    fp = FONT_PATH
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = "Noto Sans Kannada"
    else:
        # try alternate static path
        alt = os.path.join(BASE_DIR, "assets", "Noto_Sans_Kannada",
                           "static", "NotoSansKannada-Regular.ttf")
        if os.path.exists(alt):
            font_manager.fontManager.addfont(alt)
            plt.rcParams["font.family"] = "Noto Sans Kannada"
        else:
            print(f"[WARN] Kannada font not found at '{fp}'")
    _font_registered = True

_register_font()


# ── Logging ───────────────────────────────────────────────────────────────────

def log(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


# ── Image reading ─────────────────────────────────────────────────────────────

def read_image_unicode(path: str):
    """Read image from Unicode / Kannada path safely."""
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def resize_for_mediapipe(img, max_size: int = 640):
    h, w = img.shape[:2]
    if max(h, w) <= max_size:
        return img
    scale = max_size / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)


# ── Landmark normalisation ────────────────────────────────────────────────────

def normalize_hand_landmarks(raw: np.ndarray) -> np.ndarray:
    pts = raw.reshape(21, 3)
    pts = pts - pts[0]
    scale = np.max(np.abs(pts)) + 1e-8
    return (pts / scale).flatten().astype(np.float32)


def normalize_face_landmarks(raw: np.ndarray) -> np.ndarray:
    pts = raw.reshape(-1, 3)
    pts = pts - pts.mean(axis=0)
    scale = np.max(np.abs(pts)) + 1e-8
    return (pts / scale).flatten().astype(np.float32)


# ── Label map I/O ─────────────────────────────────────────────────────────────

def save_label_map(index_to_label: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in index_to_label.items()},
                  f, ensure_ascii=False, indent=2)


def load_label_map(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


# ── Sequence augmentation ─────────────────────────────────────────────────────

def augment_sequence(seq: np.ndarray,
                     copies: int = 15,
                     noise_std: float = 0.004,
                     scale_range: tuple = (0.92, 1.08),
                     shift_range: float = 0.03) -> list:
    """
    Generate `copies` augmented variants of a (T, F) sequence.
    Applies noise, random scale and small shift per copy.
    """
    results = []
    T, F = seq.shape
    for _ in range(copies):
        aug = seq.copy()
        aug += np.random.normal(0, noise_std, (T, F)).astype(np.float32)
        aug *= np.random.uniform(*scale_range)
        aug += np.random.uniform(-shift_range, shift_range, (1, F)).astype(np.float32)
        aug = np.clip(aug, -1.5, 1.5)
        results.append(aug)
    return results


# ── Matplotlib helpers ────────────────────────────────────────────────────────

def kannada_fig_setup():
    """Call before any plt figure to ensure Kannada font is active."""
    _register_font()


def save_confusion_matrix(cm, labels, title, path, normalised=False):
    """
    Save a publication-quality confusion matrix (raw or normalised).
    Uses Noto Sans Kannada for all tick labels.
    """
    import seaborn as sns
    _register_font()

    n = len(labels)
    cell = 0.65
    fig_w = max(10, n * cell + 3)
    fig_h = max(8, n * cell + 2.5)
    tick_fs = max(7, min(11, int(130 / n)))
    annot_fs = max(6, min(10, int(140 / n)))

    if normalised:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        display = cm.astype(float) / row_sums
        fmt = ".2f"
        cbar_label = "Proportion"
        title_suffix = " (Normalised)"
    else:
        display = cm
        fmt = "d"
        cbar_label = "Sample count"
        title_suffix = " (Raw Counts)"

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        display, annot=True, fmt=fmt, cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.3, linecolor="#cccccc",
        ax=ax, annot_kws={"size": annot_fs},
        cbar_kws={"label": cbar_label, "shrink": 0.75},
    )
    ax.set_title(title + title_suffix, fontsize=14, fontweight="bold", pad=14)
    ax.set_ylabel("True Label", fontsize=12, labelpad=10)
    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
    ax.tick_params(axis="x", rotation=45, labelsize=tick_fs)
    ax.tick_params(axis="y", rotation=0, labelsize=tick_fs)
    for i in range(n):
        ax.add_patch(plt.Rectangle((i, i), 1, 1,
                     fill=False, edgecolor="#111", lw=1.8))
    plt.tight_layout(pad=1.5)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    log("PLOT", f"Saved confusion matrix → '{path}'")


def save_results_table(df, path, title):
    """Save a pandas DataFrame as a PNG table image."""
    _register_font()
    n_rows, n_cols = df.shape
    fig_w = max(8, n_cols * 1.6)
    fig_h = max(2, n_rows * 0.45 + 1.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    # Format numeric columns to 4 decimal places
    cell_text = []
    for _, row in df.iterrows():
        fmt_row = []
        for v in row:
            if isinstance(v, float):
                fmt_row.append(f"{v:.4f}")
            else:
                fmt_row.append(str(v))
        cell_text.append(fmt_row)

    tbl = ax.table(
        cellText=cell_text,
        colLabels=list(df.columns),
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 1.4)
    # Style header row
    for j in range(n_cols):
        tbl[0, j].set_facecolor("#1a237e")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    # Alternating row colours
    for i in range(1, n_rows + 1):
        bg = "#e8eaf6" if i % 2 == 0 else "white"
        for j in range(n_cols):
            tbl[i, j].set_facecolor(bg)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    log("PLOT", f"Saved table → '{path}'")


# ── Kannada text on OpenCV frames ─────────────────────────────────────────────

_FONT_CACHE: dict = {}

def _pil_font(size: int):
    if size not in _FONT_CACHE:
        try:
            current_dir = os.path.dirname(os.path.abspath(__file__))

            font_path = os.path.join(
                current_dir,
                "assets",
                "Noto_Sans_Kannada",
                "NotoSansKannada-VariableFont_wdth,wght.ttf"
            )

            print("FONT PATH:", font_path)
            print("EXISTS:", os.path.exists(font_path))

            _FONT_CACHE[size] = ImageFont.truetype(font_path, size)

        except Exception as e:
            print("[ERROR] Font load failed:", e)
            _FONT_CACHE[size] = ImageFont.load_default()

    return _FONT_CACHE[size]


def put_kannada_text(frame, text, position=(10, 10),
                     font_size=60, color=(255, 255, 255)):
    """Draw Kannada Unicode text onto a BGR OpenCV frame using Pillow."""
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(position, text,
                              font=_pil_font(font_size),
                              fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_semi_transparent_rect(frame, pt1, pt2, alpha=0.55):
    overlay = frame.copy()
    cv2.rectangle(overlay, pt1, pt2, (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def confidence_bar(frame, conf, origin=(10, 10), width=200, height=14):
    x, y = origin
    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), -1)
    filled = int(conf * width)
    color = (0, 220, 80) if conf >= 0.70 else \
            (0, 180, 255) if conf >= 0.50 else (80, 80, 255)
    cv2.rectangle(frame, (x, y), (x + filled, y + height), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (130, 130, 130), 1)
