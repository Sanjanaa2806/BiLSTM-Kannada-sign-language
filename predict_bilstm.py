"""
predict_bilstm.py
=================
BiLSTM Prediction Pipeline — Kannada Sign Language
Used by both Flask app and standalone webcam prediction.

Public API:
  load_models()          → returns (SwaragaluModel, VyanjanagaluModel)
  predict_top1(fv, ...)  → (label, confidence, source)
  predict_top5(fv, ...)  → list of (label, prob) top-5

Standalone usage (webcam):
    python predict_bilstm.py
"""

import os
import sys
import time
import collections
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

from config import (
    SWARAGALU_MODEL, VYANJANAGALU_MODEL,
    SWARAGALU_LABELS_PATH, VYANJANAGALU_LABELS_PATH,
    SWARAGALU_LABELS, VYANJANAGALU_LABELS,
    CAMERA_INDEX, CONFIDENCE_THRESHOLD,
    STABLE_FRAMES, APPEND_COOLDOWN_SEC,
    FACE_FEATURES, FACE_KEY_INDICES, SINGLE_HAND_FEATURES,
    LIVE_SEQUENCE_LENGTH, SEQUENCE_LENGTH,
    FONT_PATH,
)
from utils import (
    load_label_map,
    normalize_hand_landmarks,
    normalize_face_landmarks,
    put_kannada_text,
    draw_semi_transparent_rect,
    confidence_bar,
    log,
)

MODE_AUTO      = "AUTO"
MODE_SWARAGALU = "SWARAGALU"
MODE_VYANJANAGALU = "VYANJANAGALU"


# ── Model loading ─────────────────────────────────────────────────────────────

def load_models():
    """Load both BiLSTM models. Returns (sw_model, vy_model, sw_labels, vy_labels)."""
    for path in [SWARAGALU_MODEL, VYANJANAGALU_MODEL]:
        if not os.path.exists(path):
            log("PREDICT", f"ERROR: model not found → '{path}'")
            log("PREDICT", "Run train_swaragalu_bilstm.py and train_vyanjanagalu_bilstm.py first!")
            sys.exit(1)

    log("PREDICT", "Loading Swaragalu BiLSTM model...")
    sw_model = tf.keras.models.load_model(SWARAGALU_MODEL)

    log("PREDICT", "Loading Vyanjanagalu BiLSTM model...")
    vy_model = tf.keras.models.load_model(VYANJANAGALU_MODEL)

    sw_labels = load_label_map(SWARAGALU_LABELS_PATH)
    vy_labels = load_label_map(VYANJANAGALU_LABELS_PATH)

    log("PREDICT", f"Swaragalu    : {len(sw_labels)} classes")
    log("PREDICT", f"Vyanjanagalu : {len(vy_labels)} classes")
    return sw_model, vy_model, sw_labels, vy_labels


# ── Feature extraction from live frame ───────────────────────────────────────

def extract_live_features(hand_result, face_result):
    """
    Extract (186,) feature vector from live MediaPipe results.
    Returns (vowel_feat_186, consonant_feat_186) or (None, None).
    """
    if not hand_result.multi_hand_landmarks:
        return None, None

    right = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)
    left  = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)

    for lm, info in zip(hand_result.multi_hand_landmarks,
                        hand_result.multi_handedness):
        raw = []
        for p in lm.landmark:
            raw.extend([p.x, p.y, p.z])
        feat  = normalize_hand_landmarks(np.array(raw, dtype=np.float32))
        label = info.classification[0].label
        if label == "Right":
            left  = feat
        else:
            right = feat

    hand_vec = np.concatenate([right, left])  # (126,)

    face_vec = np.zeros(FACE_FEATURES, dtype=np.float32)
    if face_result and face_result.multi_face_landmarks:
        lm = face_result.multi_face_landmarks[0].landmark
        raw = []
        for idx in FACE_KEY_INDICES:
            raw.extend([lm[idx].x, lm[idx].y, lm[idx].z])
        face_vec = normalize_face_landmarks(np.array(raw, dtype=np.float32))

    full_feat = np.concatenate([hand_vec, face_vec]).astype(np.float32)  # (186,)
    return full_feat, full_feat   # same vector; LOSO model trained on 186-d


# ── Prediction helpers ────────────────────────────────────────────────────────

def predict_top1(seq, model, labels):
    """
    seq   : (1, T, F) sequence tensor
    Returns (label_str, confidence_float)
    """
    proba = model.predict(seq, verbose=0)[0]
    idx   = int(np.argmax(proba))
    return labels.get(idx, "?"), float(proba[idx])


def predict_top5(seq, model, labels):
    """
    Returns list of (label_str, probability) for top-5 predictions.
    """
    proba  = model.predict(seq, verbose=0)[0]
    top_idx = np.argsort(proba)[::-1][:5]
    return [(labels.get(int(i), "?"), float(proba[i])) for i in top_idx]


def predict_ensemble(sw_seq, vy_seq,
                     sw_model, vy_model,
                     sw_labels, vy_labels,
                     mode=MODE_AUTO):
    """
    Run both models and return ensemble prediction.
    Returns (label, confidence, source, sw_conf, vy_conf)
    """
    sw_proba = sw_model.predict(sw_seq, verbose=0)[0]
    vy_proba = vy_model.predict(vy_seq, verbose=0)[0]

    sw_idx   = int(np.argmax(sw_proba))
    vy_idx   = int(np.argmax(vy_proba))
    sw_conf  = float(sw_proba[sw_idx])
    vy_conf  = float(vy_proba[vy_idx])
    sw_label = sw_labels.get(sw_idx, "?")
    vy_label = vy_labels.get(vy_idx, "?")

    if mode == MODE_SWARAGALU:
        return sw_label, sw_conf, "SWARAGALU", sw_conf, vy_conf
    elif mode == MODE_VYANJANAGALU:
        return vy_label, vy_conf, "VYANJANAGALU", sw_conf, vy_conf
    else:  # AUTO
        if sw_conf >= vy_conf:
            return sw_label, sw_conf, "SWARAGALU", sw_conf, vy_conf
        else:
            return vy_label, vy_conf, "VYANJANAGALU", sw_conf, vy_conf


def predict_top5_ensemble(sw_seq, vy_seq,
                           sw_model, vy_model,
                           sw_labels, vy_labels,
                           mode=MODE_AUTO):
    """
    Returns top-5 predictions as list of (label, prob) dicts.
    Used by Flask frontend for pie chart.
    """
    _, _, source, sw_conf, vy_conf = predict_ensemble(
        sw_seq, vy_seq, sw_model, vy_model,
        sw_labels, vy_labels, mode
    )

    if source == "SWARAGALU":
        proba  = sw_model.predict(sw_seq, verbose=0)[0]
        labels = sw_labels
    else:
        proba  = vy_model.predict(vy_seq, verbose=0)[0]
        labels = vy_labels

    top_idx = np.argsort(proba)[::-1][:5]
    return [
        {"label": labels.get(int(i), "?"), "prob": round(float(proba[i]), 4)}
        for i in top_idx
    ]


# ── Standalone webcam prediction ──────────────────────────────────────────────

def run_webcam():
    sw_model, vy_model, sw_labels, vy_labels = load_models()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log("PREDICT", "ERROR: Cannot open webcam")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=0.60, min_tracking_confidence=0.55)
    face  = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1,
        min_detection_confidence=0.50, min_tracking_confidence=0.50,
        refine_landmarks=False)

    mp_drawing = mp.solutions.drawing_utils
    mp_styles  = mp.solutions.drawing_styles
    mp_hands_s = mp.solutions.hands
    mp_face_s  = mp.solutions.face_mesh

    sw_buf = collections.deque(maxlen=LIVE_SEQUENCE_LENGTH)
    vy_buf = collections.deque(maxlen=LIVE_SEQUENCE_LENGTH)

    text_buffer      = ""
    last_label       = None
    stable_count     = 0
    last_append_time = 0.0
    mode             = MODE_AUTO
    label = confidence = source = None
    sw_conf = vy_conf = 0.0

    log("PREDICT", "=" * 55)
    log("PREDICT", "Kannada Sign Language — BiLSTM Ensemble")
    log("PREDICT", "V=Swaragalu | N=Vyanjanagalu | A=Auto | Q=Quit")
    log("PREDICT", "=" * 55)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hand_result = hands.process(rgb)
        face_result = face.process(rgb)
        num_hands   = (len(hand_result.multi_hand_landmarks)
                       if hand_result.multi_hand_landmarks else 0)

        # Draw landmarks
        if hand_result.multi_hand_landmarks:
            for hlm in hand_result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hlm, mp_hands_s.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style())
        if face_result.multi_face_landmarks:
            for flm in face_result.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    frame, flm, mp_face_s.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(160, 160, 160), thickness=1))

        sw_feat, vy_feat = extract_live_features(hand_result, face_result)
        if sw_feat is not None:
            sw_buf.append(sw_feat)
            vy_buf.append(vy_feat)
        buf_fill = len(sw_buf)

        if buf_fill == LIVE_SEQUENCE_LENGTH:
            sw_seq = np.array(sw_buf, dtype=np.float32)[np.newaxis]
            vy_seq = np.array(vy_buf, dtype=np.float32)[np.newaxis]
            label, confidence, source, sw_conf, vy_conf = predict_ensemble(
                sw_seq, vy_seq, sw_model, vy_model, sw_labels, vy_labels, mode
            )
            print(f"\r  >>> {label}  ({confidence*100:.0f}%)  [{source}]    ",
                  end="", flush=True)

        now = time.time()
        if (label and confidence >= CONFIDENCE_THRESHOLD
                and label == last_label
                and (now - last_append_time) >= APPEND_COOLDOWN_SEC):
            stable_count += 1
            if stable_count >= STABLE_FRAMES:
                text_buffer     += label
                last_append_time = now
                stable_count     = 0
                log("PREDICT", f"[{source}] '{label}' → '{text_buffer}'")
        else:
            stable_count = max(0, stable_count - 2)
        last_label = label

        # ── Draw UI ───────────────────────────────────────────────────────────
        bx, by, bw, bh = w - 285, 8, 270, 270
        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (20, 20, 20), -1)
        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0, 200, 100), 2)

        if label and confidence >= CONFIDENCE_THRESHOLD:
            frame = put_kannada_text(frame, label,
                                     (bx + 30, by + 120),
                                     font_size=120,
                                     color=(255, 255, 255))
            src_col = (0,255,255) if source=="SWARAGALU" else (255,200,0)
            cv2.putText(frame, f"{confidence*100:.0f}%  {source}",
                        (bx+10, by+bh+30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, src_col, 2)
        else:
            hint = "Show hand..." if num_hands == 0 else f"Buf:{buf_fill}/{LIVE_SEQUENCE_LENGTH}"
            cv2.putText(frame, hint, (bx+20, by+145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120,120,120), 2)

        # Status panel
        cv2.rectangle(frame, (0,0), (260, 120), (0,0,0), -1)
        hc = (0,220,0) if num_hands > 0 else (0,0,200)
        cv2.putText(frame, f"Hands: {num_hands}", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, hc, 2)
        mc = (200,200,200) if mode==MODE_AUTO \
             else (0,255,255) if mode==MODE_SWARAGALU else (255,200,0)
        cv2.putText(frame, f"Mode: {mode}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, mc, 2)
        sp = min(stable_count / max(STABLE_FRAMES,1), 1.0)
        cv2.putText(frame, "Stable:", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)
        cv2.rectangle(frame,(80,80),(250,97),(50,50,50),-1)
        cv2.rectangle(frame,(80,80),(80+int(sp*170),97),(0,200,80),-1)

        # Bottom bar
        cv2.rectangle(frame, (0, h-45), (w, h), (0,0,0), -1)
        cv2.putText(frame,
                    "Q=Quit  C=Clear  R=Reset  V=Swaragalu  N=Vyanjanagalu  A=Auto",
                    (10, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150,150,150), 1)

        cv2.imshow("Kannada Sign Language — BiLSTM", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27): break
        elif key in (ord("c"), ord("C")):   text_buffer = ""
        elif key == ord(" "):               text_buffer += " "
        elif key in (ord("v"), ord("V")):   mode = MODE_SWARAGALU
        elif key in (ord("n"), ord("N")):   mode = MODE_VYANJANAGALU
        elif key in (ord("a"), ord("A")):   mode = MODE_AUTO
        elif key in (ord("r"), ord("R")):
            sw_buf.clear(); vy_buf.clear()
            label = confidence = source = None

    cap.release()
    cv2.destroyAllWindows()
    log("PREDICT", f"Final text: '{text_buffer}'")


if __name__ == "__main__":
    run_webcam()
