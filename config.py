"""
config.py
=========
Kannada Sign Language — BiLSTM System
Swaragalu (13 vowels) + Vyanjanagalu (34 consonants)
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Font ──────────────────────────────────────────────────────────────────────
FONT_PATH = os.path.join(BASE_DIR, "assets", "NotoSansKannada-Regular.ttf")

# ── Labels ────────────────────────────────────────────────────────────────────
SWARAGALU_LABELS = [
    "ಅ", "ಅಂ", "ಅಃ", "ಆ", "ಇ",
    "ಈ", "ಉ", "ಊ", "ಋ", "ಎ",
    "ಏ", "ಐ", "ಔ",
]
NUM_SWARAGALU_CLASSES = len(SWARAGALU_LABELS)    # 13

VYANJANAGALU_LABELS = [
    "ಕ", "ಖ", "ಗ", "ಘ", "ಙ",
    "ಚ", "ಛ", "ಜ", "ಝ", "ಞ",
    "ಟ", "ಠ", "ಡ", "ಢ", "ಣ",
    "ತ", "ಥ", "ದ", "ಧ", "ನ",
    "ಪ", "ಫ", "ಬ", "ಭ", "ಮ",
    "ಯ", "ರ", "ಲ", "ಳ", "ವ",
    "ಶ", "ಷ", "ಸ", "ಹ",
]
NUM_VYANJANAGALU_CLASSES = len(VYANJANAGALU_LABELS)  # 34

# ── Dataset paths ─────────────────────────────────────────────────────────────
SWARAGALU_DATASET_DIR    = "dataset_vowels"
VYANJANAGALU_DATASET_DIR = "dataset_consonants"
LOSO_DATASET_DIR         = "ds_vow"

# ── Model / results paths ─────────────────────────────────────────────────────
MODEL_DIR          = os.path.join("models", "bilstm_results")
SWARAGALU_MODEL    = os.path.join(MODEL_DIR, "swaragalu_bilstm.h5")
VYANJANAGALU_MODEL = os.path.join(MODEL_DIR, "vyanjanagalu_bilstm.h5")
SWARAGALU_LABELS_PATH    = os.path.join(MODEL_DIR, "swaragalu_labels.json")
VYANJANAGALU_LABELS_PATH = os.path.join(MODEL_DIR, "vyanjanagalu_labels.json")

# ── MediaPipe landmark dimensions ────────────────────────────────────────────
NUM_LANDMARKS        = 21
COORDS_PER_POINT     = 3
SINGLE_HAND_FEATURES = NUM_LANDMARKS * COORDS_PER_POINT    # 63
BOTH_HANDS_FEATURES  = SINGLE_HAND_FEATURES * 2            # 126
NUM_FACE_KEYPOINTS   = 20
FACE_FEATURES        = NUM_FACE_KEYPOINTS * COORDS_PER_POINT  # 60
FEATURE_SIZE         = BOTH_HANDS_FEATURES + FACE_FEATURES    # 186

FACE_KEY_INDICES = [
    70, 63, 300, 293,
    33, 133, 362, 263,
    1, 4,
    61, 291, 13, 14, 17,
    234, 454, 152, 10, 9,
]

# ── BiLSTM sequence settings ──────────────────────────────────────────────────
SEQUENCE_LENGTH      = 20   # frames per sequence
AUGMENT_COPIES       = 15   # synthetic copies per image
LIVE_SEQUENCE_LENGTH = 20   # rolling window for live prediction

# ── Training hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE    = 32
EPOCHS        = 30
LEARNING_RATE = 0.001
RANDOM_SEED   = 42

# ── Random split ratios ───────────────────────────────────────────────────────
SPLIT_RATIOS = [
    (0.70, 0.30),   # 70:30
    (0.80, 0.20),   # 80:20
    (0.60, 0.40),   # 60:40
]

# ── Real-time prediction ──────────────────────────────────────────────────────
CAMERA_INDEX          = 0
CONFIDENCE_THRESHOLD  = 0.55
STABLE_FRAMES         = 15
APPEND_COOLDOWN_SEC   = 2.0

# ── Index mappings ────────────────────────────────────────────────────────────
SWARAGALU_INDEX_TO_LABEL    = {i: l for i, l in enumerate(SWARAGALU_LABELS)}
VYANJANAGALU_INDEX_TO_LABEL = {i: l for i, l in enumerate(VYANJANAGALU_LABELS)}

# ── Valid extensions ──────────────────────────────────────────────────────────
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
