"""
dataset.py
==========
Dataset builder for BiLSTM Kannada Sign Language.

For image datasets (dataset_vowels / dataset_consonants):
  Each image → 1 base sequence + AUGMENT_COPIES augmented sequences.
  Sequence shape: (SEQUENCE_LENGTH, FEATURE_SIZE)

For LOSO dataset (ds_vow):
  Returns X, y, persons arrays without augmentation.
  persons = subject folder name (P1, P2, ...).

Public API:
  build_swaragalu_dataset()    → X, y, groups
  build_vyanjanagalu_dataset() → X, y, groups
  build_loso_dataset()         → X, y, persons
"""

import os
import sys
import cv2
import numpy as np
import mediapipe as mp

from config import (
    SWARAGALU_DATASET_DIR, VYANJANAGALU_DATASET_DIR, LOSO_DATASET_DIR,
    SWARAGALU_LABELS, VYANJANAGALU_LABELS,
    NUM_SWARAGALU_CLASSES, NUM_VYANJANAGALU_CLASSES,
    FEATURE_SIZE, SINGLE_HAND_FEATURES,
    BOTH_HANDS_FEATURES, FACE_FEATURES, FACE_KEY_INDICES,
    SEQUENCE_LENGTH, AUGMENT_COPIES, VALID_EXT,
)
from utils import (
    read_image_unicode, resize_for_mediapipe,
    normalize_hand_landmarks, normalize_face_landmarks,
    augment_sequence, log,
)

# ── MediaPipe setup ────────────────────────────────────────────────────────────
_mp_hands = mp.solutions.hands
_mp_face  = mp.solutions.face_mesh

_HANDS_STATIC = _mp_hands.Hands(
    static_image_mode=True, max_num_hands=2,
    min_detection_confidence=0.30,
)
_FACE_STATIC = _mp_face.FaceMesh(
    static_image_mode=True, max_num_faces=1,
    min_detection_confidence=0.30, refine_landmarks=False,
)


# ── Per-frame feature extraction ──────────────────────────────────────────────

def _extract_hand_vec(hand_result):
    """
    Returns (right_63, left_63) or (None, None).
    Mirror fix: webcam swaps Left / Right labels.
    """
    if not hand_result.multi_hand_landmarks:
        return None, None

    right = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)
    left  = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)

    for lm, info in zip(hand_result.multi_hand_landmarks,
                        hand_result.multi_handedness):
        label = info.classification[0].label
        raw = []
        for p in lm.landmark:
            raw.extend([p.x, p.y, p.z])
        feat = normalize_hand_landmarks(np.array(raw, dtype=np.float32))
        if label == "Right":
            left  = feat
        else:
            right = feat

    # Fallback: if both zeros, assign first hand to right
    if not np.any(right) and not np.any(left):
        raw = []
        for p in hand_result.multi_hand_landmarks[0].landmark:
            raw.extend([p.x, p.y, p.z])
        right = normalize_hand_landmarks(np.array(raw, dtype=np.float32))

    return right, left


def _extract_face_vec(face_result):
    """Returns (60,) face features or zeros if no face detected."""
    if not face_result or not face_result.multi_face_landmarks:
        return np.zeros(FACE_FEATURES, dtype=np.float32)
    lm = face_result.multi_face_landmarks[0].landmark
    raw = []
    for idx in FACE_KEY_INDICES:
        raw.extend([lm[idx].x, lm[idx].y, lm[idx].z])
    return normalize_face_landmarks(np.array(raw, dtype=np.float32))


def extract_features(image_bgr, use_face: bool = True):
    """
    Extract (186,) feature vector from a single BGR image.
    Returns None if no hand detected.
    """
    image_bgr = resize_for_mediapipe(image_bgr)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    hand_result = _HANDS_STATIC.process(rgb)
    right, left = _extract_hand_vec(hand_result)
    if right is None:
        return None

    hand_vec = np.concatenate([right, left])  # (126,)

    if use_face:
        face_result = _FACE_STATIC.process(rgb)
        face_vec = _extract_face_vec(face_result)
    else:
        face_vec = np.zeros(FACE_FEATURES, dtype=np.float32)

    return np.concatenate([hand_vec, face_vec]).astype(np.float32)  # (186,)


# ── Image → sequence ──────────────────────────────────────────────────────────

def image_to_sequences(img_bgr, use_face: bool) -> list:
    """
    Convert a single image to SEQUENCE_LENGTH-frame synthetic sequences.
    Returns list of (SEQUENCE_LENGTH, FEATURE_SIZE) arrays.
    Includes 1 base sequence + AUGMENT_COPIES augmented variants.
    """
    feat = extract_features(img_bgr, use_face=use_face)
    if feat is None:
        return []

    F = feat.shape[0]
    # Base: repeat with tiny per-frame micro-jitter to mimic natural tremor
    base_seq = np.stack([
        feat + np.random.normal(0, 0.002, F).astype(np.float32)
        for _ in range(SEQUENCE_LENGTH)
    ])  # (T, F)

    aug_seqs = augment_sequence(base_seq, copies=AUGMENT_COPIES)
    return [base_seq] + aug_seqs


# ── Generic dataset builder ────────────────────────────────────────────────────

def _build_seq(dataset_dir, labels, num_classes, use_face, tag):
    """
    Build sequence dataset from a labelled image folder.
    Returns X (N, T, F), y (N,), groups (N,)
    groups: original images and their mirrors share a group ID.
    """
    if not os.path.isdir(dataset_dir):
        log(tag, f"ERROR: '{dataset_dir}' not found!")
        sys.exit(1)

    X_list, y_list, g_list = [], [], []
    total_ok = total_skip = 0
    group_counter = 0

    log(tag, f"Scanning '{dataset_dir}' — {num_classes} classes")
    log(tag, f"Sequence: ({SEQUENCE_LENGTH}, {FEATURE_SIZE}) | "
             f"Augment copies: {AUGMENT_COPIES}")
    log(tag, "-" * 65)

    for class_idx, label in enumerate(labels):
        class_folder = os.path.join(dataset_dir, label)
        if not os.path.isdir(class_folder):
            log(tag, f"  [WARN] ({label}): folder not found → skipping")
            continue

        all_files = sorted([
            f for f in os.listdir(class_folder)
            if os.path.splitext(f)[1].lower() in VALID_EXT
        ])

        # Separate originals from mirror_*.* files
        originals = [f for f in all_files if not f.startswith("mirror_")]
        mirrors   = [f for f in all_files if f.startswith("mirror_")]

        # Map stem → group ID for originals
        stem_to_group = {}
        for fname in originals:
            stem = os.path.splitext(fname)[0]
            stem_to_group[stem] = group_counter
            group_counter += 1

        def _mirror_gid(mfname):
            nonlocal group_counter
            stem = os.path.splitext(mfname)[0][len("mirror_"):]
            if stem in stem_to_group:
                return stem_to_group[stem]
            gid = group_counter
            group_counter += 1
            return gid

        ok = skip = 0
        for fname in all_files:
            img = read_image_unicode(os.path.join(class_folder, fname))
            if img is None:
                skip += 1
                continue

            seqs = image_to_sequences(img, use_face)
            if not seqs:
                skip += 1
                continue

            gid = (_mirror_gid(fname) if fname.startswith("mirror_")
                   else stem_to_group[os.path.splitext(fname)[0]])

            for seq in seqs:
                X_list.append(seq)
                y_list.append(class_idx)
                g_list.append(gid)
            ok += len(seqs)

        total_ok   += ok
        total_skip += skip
        log(tag, f"  [{class_idx:2d}] {label:5s}: "
                 f"{ok:6d} seqs ({len(all_files)} imgs) | {skip} failed")

    log(tag, "-" * 65)
    log(tag, f"Total sequences: {total_ok} | Failed: {total_skip}")

    if total_ok == 0:
        log(tag, "ERROR: 0 sequences extracted! Check dataset folders.")
        sys.exit(1)

    X      = np.array(X_list, dtype=np.float32)
    y      = np.array(y_list,  dtype=np.int32)
    groups = np.array(g_list,  dtype=np.int32)
    log(tag, f"X: {X.shape}  y: {y.shape}  groups: {groups.shape}")
    return X, y, groups


# ── LOSO dataset builder ──────────────────────────────────────────────────────

def build_loso_dataset():
    """
    Load ds_vow/ for LOSO evaluation.
    Handles subjects with missing classes gracefully.

    Returns:
        X       : (N, FEATURE_SIZE) float32
        y       : (N,) int32
        persons : (N,) object — subject folder names
    """
    dataset_dir = LOSO_DATASET_DIR
    if not os.path.isdir(dataset_dir):
        log("LOSO", f"ERROR: '{dataset_dir}' not found!")
        sys.exit(1)

    X_list, y_list, p_list = [], [], []
    subjects = sorted([
        p for p in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, p))
    ])

    log("LOSO", f"Found subjects: {subjects}")

    for person in subjects:
        p_path = os.path.join(dataset_dir, person)
        ok = skip = 0

        for class_idx, label in enumerate(SWARAGALU_LABELS):
            c_path = os.path.join(p_path, label)
            if not os.path.isdir(c_path):
                # This person is missing this class — skip gracefully
                continue

            for fname in os.listdir(c_path):
                if os.path.splitext(fname)[1].lower() not in VALID_EXT:
                    continue
                img = read_image_unicode(os.path.join(c_path, fname))
                if img is None:
                    skip += 1
                    continue
                feat = extract_features(img, use_face=True)
                if feat is None:
                    skip += 1
                    continue
                X_list.append(feat)
                y_list.append(class_idx)
                p_list.append(person)
                ok += 1

        log("LOSO", f"  {person}: {ok} samples  |  {skip} skipped")

    if len(X_list) == 0:
        log("LOSO", "ERROR: 0 samples loaded from ds_vow!")
        sys.exit(1)

    X       = np.array(X_list, dtype=np.float32)
    y       = np.array(y_list,  dtype=np.int32)
    persons = np.array(p_list)
    log("LOSO", f"Total: X={X.shape}  y={y.shape}")
    return X, y, persons


# ── Public API ─────────────────────────────────────────────────────────────────

def build_swaragalu_dataset():
    """Swaragalu (vowels) with face landmarks. Returns X, y, groups."""
    return _build_seq(
        SWARAGALU_DATASET_DIR, SWARAGALU_LABELS,
        NUM_SWARAGALU_CLASSES, use_face=True, tag="SWARAGALU"
    )


def build_vyanjanagalu_dataset():
    """Vyanjanagalu (consonants) hand-only. Returns X, y, groups."""
    return _build_seq(
        VYANJANAGALU_DATASET_DIR, VYANJANAGALU_LABELS,
        NUM_VYANJANAGALU_CLASSES, use_face=False, tag="VYANJANAGALU"
    )
