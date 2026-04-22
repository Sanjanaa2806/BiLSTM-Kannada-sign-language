"""
predict.py  -  Real-Time Prediction  |  MediaPipe + LSTM Edition
"""

import time
import sys
import collections
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont
import os

from config import (
    VOWEL_MODEL_PATH, CONSONANT_MODEL_PATH,
    VOWEL_LABELS_PATH, CONSONANT_LABELS_PATH,
    CAMERA_INDEX, CONFIDENCE_THRESHOLD,
    STABLE_FRAMES, APPEND_COOLDOWN_SEC,
    LIVE_SEQUENCE_LENGTH,
    FACE_FEATURES, FACE_KEY_INDICES, SINGLE_HAND_FEATURES,
    FONT_PATH,
)
from utils import (
    load_label_map,
    normalize_hand_landmarks,
    normalize_face_landmarks,
    log,
)

MODE_AUTO      = "AUTO"
MODE_VOWEL     = "VOWEL"
MODE_CONSONANT = "CONSONANT"


def draw_kannada_letter(frame, letter, font_path, size=220):
    """
    Draw a single large Kannada letter in the TOP-RIGHT corner.
    White text on black background — always visible.
    """
    # Black box top-right
    h, w = frame.shape[:2]
    bx, by, bw, bh = w - 280, 5, 265, 265
    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (30, 30, 30), -1)
    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (255, 255, 255), 2)

    # Render Kannada letter with Pillow
    try:
        font    = ImageFont.truetype(font_path, size)
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw    = ImageDraw.Draw(img_pil)
        draw.text((bx + 20, by + 10), letter, font=font, fill=(255, 255, 255))
        frame   = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        # If font fails just write with cv2
        cv2.putText(frame, letter, (bx+20, by+180),
                    cv2.FONT_HERSHEY_SIMPLEX, 4.0, (255,255,255), 5)
    return frame


def load_models():
    for path in [VOWEL_MODEL_PATH, CONSONANT_MODEL_PATH]:
        if not os.path.exists(path):
            log("PREDICT", f"ERROR: model not found -> '{path}'")
            sys.exit(1)
    log("PREDICT", "Loading vowel LSTM ...")
    vowel_model     = tf.keras.models.load_model(VOWEL_MODEL_PATH)
    log("PREDICT", "Loading consonant LSTM ...")
    consonant_model = tf.keras.models.load_model(CONSONANT_MODEL_PATH)
    vowel_labels     = load_label_map(VOWEL_LABELS_PATH)
    consonant_labels = load_label_map(CONSONANT_LABELS_PATH)
    log("PREDICT", f"Ready! Vowel:{len(vowel_labels)} Consonant:{len(consonant_labels)}")
    return vowel_model, consonant_model, vowel_labels, consonant_labels


def create_detectors():
    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=0.60, min_tracking_confidence=0.55)
    face = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1,
        min_detection_confidence=0.50, min_tracking_confidence=0.50,
        refine_landmarks=False)
    return hands, face


def extract_features(hand_result, face_result):
    if not hand_result.multi_hand_landmarks:
        return None, None
    right = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)
    left  = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)
    for lm, info in zip(hand_result.multi_hand_landmarks,
                        hand_result.multi_handedness):
        raw = []
        for p in lm.landmark:
            raw.extend([p.x, p.y, p.z])
        feat = normalize_hand_landmarks(np.array(raw, dtype=np.float32))
        if info.classification[0].label == "Right":
            left = feat
        else:
            right = feat
    hand_vec = np.concatenate([right, left])
    face_vec = np.zeros(FACE_FEATURES, dtype=np.float32)
    if face_result and face_result.multi_face_landmarks:
        lm  = face_result.multi_face_landmarks[0].landmark
        raw = []
        for idx in FACE_KEY_INDICES:
            raw.extend([lm[idx].x, lm[idx].y, lm[idx].z])
        face_vec = normalize_face_landmarks(np.array(raw, dtype=np.float32))
    return np.concatenate([hand_vec, face_vec]).astype(np.float32), hand_vec.astype(np.float32)


def do_predict(v_seq, c_seq, vowel_model, consonant_model,
               vowel_labels, consonant_labels, mode):
    v_p = vowel_model.predict(v_seq,     verbose=0)[0]
    c_p = consonant_model.predict(c_seq, verbose=0)[0]
    vi, vc = int(np.argmax(v_p)), float(np.max(v_p))
    ci, cc = int(np.argmax(c_p)), float(np.max(c_p))
    vl = vowel_labels.get(vi, "?")
    cl = consonant_labels.get(ci, "?")
    log("DEBUG", f"Vowel={vl}({vc*100:.1f}%)  Consonant={cl}({cc*100:.1f}%)  Threshold={CONFIDENCE_THRESHOLD}")
    if mode == MODE_VOWEL:       return vl, vc, "VOWEL"
    elif mode == MODE_CONSONANT: return cl, cc, "CONSONANT"
    else:
        return (vl, vc, "VOWEL") if vc >= cc else (cl, cc, "CONSONANT")


def run():
    vowel_model, consonant_model, vowel_labels, consonant_labels = load_models()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log("PREDICT", "ERROR: Cannot open webcam")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    hand_det, face_det = create_detectors()
    mp_drawing = mp.solutions.drawing_utils
    mp_styles  = mp.solutions.drawing_styles
    mp_hands   = mp.solutions.hands
    mp_face    = mp.solutions.face_mesh

    vowel_buf     = collections.deque(maxlen=LIVE_SEQUENCE_LENGTH)
    consonant_buf = collections.deque(maxlen=LIVE_SEQUENCE_LENGTH)

    text_buffer      = ""
    last_label       = None
    stable_count     = 0
    last_append_time = 0.0
    mode             = MODE_AUTO
    label = confidence = source = None

    log("PREDICT", "Webcam open! Q=Quit C=Clear R=Reset V=Vowel N=Consonant A=Auto")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hand_result = hand_det.process(rgb)
        face_result = face_det.process(rgb)
        num_hands   = len(hand_result.multi_hand_landmarks) \
                      if hand_result.multi_hand_landmarks else 0

        # Draw landmarks
        if hand_result.multi_hand_landmarks:
            for hlm in hand_result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hlm, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style())

        # Buffer
        vf, cf = extract_features(hand_result, face_result)
        if vf is not None:
            vowel_buf.append(vf)
            consonant_buf.append(cf)
        buf_fill = len(vowel_buf)

        # Predict
        if buf_fill == LIVE_SEQUENCE_LENGTH:
            v_seq = np.array(vowel_buf,     dtype=np.float32)[np.newaxis]
            c_seq = np.array(consonant_buf, dtype=np.float32)[np.newaxis]
            label, confidence, source = do_predict(
                v_seq, c_seq, vowel_model, consonant_model,
                vowel_labels, consonant_labels, mode)

        # Stable append
        now = time.time()
        if (label and confidence >= CONFIDENCE_THRESHOLD
                and label == last_label
                and (now - last_append_time) >= APPEND_COOLDOWN_SEC):
            stable_count += 1
            if stable_count >= STABLE_FRAMES:
                text_buffer     += label
                last_append_time = now
                stable_count     = 0
                log("PREDICT", f"APPENDED '{label}' -> '{text_buffer}'")
        else:
            stable_count = max(0, stable_count - 1)
        last_label = label

        # ── DRAW UI ───────────────────────────────────────────────────────────

        # 1) Show predicted letter — big white box top right
        if label and confidence >= CONFIDENCE_THRESHOLD:
            frame = draw_kannada_letter(frame, label, FONT_PATH, size=200)
            # confidence below box
            cv2.putText(frame, f"{confidence*100:.0f}% {source}",
                        (w - 275, 290),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0,255,255) if source=="VOWEL" else (255,200,0), 2)
        else:
            # show waiting box
            cv2.rectangle(frame, (w-280, 5), (w-15, 270), (30,30,30), -1)
            cv2.rectangle(frame, (w-280, 5), (w-15, 270), (100,100,100), 2)
            if buf_fill < LIVE_SEQUENCE_LENGTH:
                pct = int((buf_fill / LIVE_SEQUENCE_LENGTH) * 100)
                cv2.putText(frame, f"Loading {pct}%",
                            (w-260, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150,150,150), 2)
            else:
                cv2.putText(frame, "Low conf",
                            (w-250, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80,80,255), 2)
                cv2.putText(frame, "Show sign",
                            (w-255, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80,80,255), 2)

        # 2) Top-left status panel
        cv2.rectangle(frame, (0,0), (270, 115), (0,0,0), -1)

        hc = (0,220,0) if num_hands > 0 else (0,0,220)
        cv2.putText(frame, f"Hands: {num_hands}", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, hc, 2)

        mc = (200,200,200) if mode==MODE_AUTO \
             else (0,255,255) if mode==MODE_VOWEL else (255,200,0)
        cv2.putText(frame, f"Mode: {mode}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, mc, 2)

        # stable bar
        sp = min(stable_count / max(STABLE_FRAMES,1), 1.0)
        cv2.putText(frame, "Stable:", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)
        cv2.rectangle(frame, (80,80), (250,97), (50,50,50), -1)
        cv2.rectangle(frame, (80,80), (80+int(sp*170),97), (0,200,80), -1)

        # 3) Bottom info bar
        cv2.rectangle(frame, (0, h-45), (w, h), (0,0,0), -1)
        cv2.putText(frame,
                    "Q=Quit  C=Clear  R=Reset  V=Vowel  N=Consonant  A=Auto  SPACE=Space",
                    (10, h-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,160), 1)

        # 4) Last predicted letter also shown BIG in terminal-style on screen
        if label:
            cv2.putText(frame, f">> {label} ({confidence*100:.0f}%)",
                        (10, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (0, 255, 100) if confidence >= CONFIDENCE_THRESHOLD else (100,100,100),
                        2)

        cv2.imshow("Kannada Sign Language - LSTM", frame)

        key = cv2.waitKey(1) & 0xFF
        if   key in (ord("q"), ord("Q"), 27): break
        elif key in (ord("c"), ord("C")):     text_buffer = ""; log("PREDICT","Cleared")
        elif key == ord(" "):                  text_buffer += " "
        elif key in (ord("v"), ord("V")):     mode = MODE_VOWEL;     log("PREDICT","Vowel mode")
        elif key in (ord("n"), ord("N")):     mode = MODE_CONSONANT; log("PREDICT","Consonant mode")
        elif key in (ord("a"), ord("A")):     mode = MODE_AUTO;      log("PREDICT","Auto mode")
        elif key in (ord("r"), ord("R")):
            vowel_buf.clear(); consonant_buf.clear()
            label = confidence = source = None
            log("PREDICT","Reset")

    cap.release()
    cv2.destroyAllWindows()
    log("PREDICT", f"Final text: '{text_buffer}'")


if __name__ == "__main__":
    run()
