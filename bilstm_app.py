"""
bilstm_app.py
=============
BiLSTM Flask Frontend — Kannada Sign Language Recognition
Run: python bilstm_app.py  →  http://localhost:5005

Replaces KNN with BiLSTM.
Maintains same routes, same UI templates.
Added: rolling LSTM buffer for live webcam prediction.
"""

import sys
import os
import cv2
import numpy as np
import threading
import time
import json
import collections

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "..", "..")
sys.path.insert(0, ROOT)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import mediapipe as mp
import tensorflow as tf

_hands_sol = mp.solutions.hands
_face_sol  = mp.solutions.face_mesh

from flask import Flask, render_template, Response, jsonify

from config import (
    CAMERA_INDEX, STABLE_FRAMES, APPEND_COOLDOWN_SEC,
    FACE_FEATURES, FACE_KEY_INDICES, SINGLE_HAND_FEATURES,
    SWARAGALU_MODEL, VYANJANAGALU_MODEL,
    SWARAGALU_LABELS_PATH, VYANJANAGALU_LABELS_PATH,
    CONFIDENCE_THRESHOLD, LIVE_SEQUENCE_LENGTH,
)
from utils import normalize_hand_landmarks, normalize_face_landmarks
from predict_bilstm import (
    predict_ensemble, predict_top5_ensemble,
    MODE_AUTO, MODE_SWARAGALU, MODE_VYANJANAGALU,
)

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

ALGO_NAME  = "BiLSTM"
ALGO_COLOR = "#7c3aed"
PORT       = 5005


# ── Load label maps ───────────────────────────────────────────────────────────

def _load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


# ── Load models ───────────────────────────────────────────────────────────────

models_ok    = False
sw_model     = vy_model = None
sw_labels    = vy_labels = {}

try:
    print("[BiLSTM] Loading Swaragalu model...")
    sw_model  = tf.keras.models.load_model(
        os.path.join(ROOT, SWARAGALU_MODEL)
    )
    print("[BiLSTM] Loading Vyanjanagalu model...")
    vy_model  = tf.keras.models.load_model(
        os.path.join(ROOT, VYANJANAGALU_MODEL)
    )
    sw_labels = _load_labels(os.path.join(ROOT, SWARAGALU_LABELS_PATH))
    vy_labels = _load_labels(os.path.join(ROOT, VYANJANAGALU_LABELS_PATH))
    models_ok = True
    print(f"[BiLSTM] Models loaded! "
          f"Swaragalu:{len(sw_labels)}  Vyanjanagalu:{len(vy_labels)}")
except Exception as e:
    print(f"[BiLSTM] Model load error: {e}")
    print("[BiLSTM] Train models first: python train_swaragalu_bilstm.py")


# ── MediaPipe detectors ────────────────────────────────────────────────────────

hands_det = _hands_sol.Hands(
    static_image_mode=False, max_num_hands=2,
    min_detection_confidence=0.50, min_tracking_confidence=0.45
)
face_det = _face_sol.FaceMesh(
    static_image_mode=False, max_num_faces=1,
    min_detection_confidence=0.50, min_tracking_confidence=0.50,
    refine_landmarks=False
)


# ── Feature extraction ────────────────────────────────────────────────────────

def build_features(h_res, f_res):
    """
    Extract (186,) feature vector from MediaPipe results.
    Returns None if no hand detected.
    """
    if not h_res.multi_hand_landmarks:
        return None

    right = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)
    left  = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)

    for hm, hd in zip(h_res.multi_hand_landmarks, h_res.multi_handedness):
        raw  = [v for lm in hm.landmark for v in (lm.x, lm.y, lm.z)]
        feat = normalize_hand_landmarks(np.array(raw, dtype=np.float32))
        if hd.classification[0].label == "Right":
            left = feat
        else:
            right = feat

    hand_vec = np.concatenate([right, left])

    face_vec = np.zeros(FACE_FEATURES, dtype=np.float32)
    if f_res.multi_face_landmarks:
        flm = f_res.multi_face_landmarks[0].landmark
        raw = [v for idx in FACE_KEY_INDICES
               for v in (flm[idx].x, flm[idx].y, flm[idx].z)]
        face_vec = normalize_face_landmarks(np.array(raw, dtype=np.float32))

    return np.concatenate([hand_vec, face_vec]).astype(np.float32)


# ── Shared state ──────────────────────────────────────────────────────────────

state = {
    "running":      False,
    "prediction":   "",
    "confidence":   0.0,
    "source":       "",
    "sw_conf":      0.0,
    "vy_conf":      0.0,
    "top5":         [],
    "text_buffer":  "",
    "num_hands":    0,
    "face_detected": False,
    "stable_count": 0,
    "mode":         "AUTO",
    "frame":        None,
    "lock":         threading.Lock(),
    "algo":         ALGO_NAME,
    "color":        ALGO_COLOR,
    "buf_fill":     0,
}


# ── Camera loop ───────────────────────────────────────────────────────────────

def camera_loop():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[BiLSTM] Cannot open camera")
        state["running"] = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    print("[BiLSTM] Camera opened!")

    sw_buf = collections.deque(maxlen=LIVE_SEQUENCE_LENGTH)
    vy_buf = collections.deque(maxlen=LIVE_SEQUENCE_LENGTH)

    last_label = None
    stable     = 0
    last_time  = 0.0

    while state["running"]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h_res = hands_det.process(rgb)
        f_res = face_det.process(rgb)

        num_hands    = (len(h_res.multi_hand_landmarks)
                        if h_res.multi_hand_landmarks else 0)
        face_det_ok  = f_res.multi_face_landmarks is not None

        # Build feature vector and push to buffer
        feat = build_features(h_res, f_res)
        if feat is not None:
            sw_buf.append(feat)
            vy_buf.append(feat)

        buf_fill = len(sw_buf)
        label = conf = source = ""
        sw_c = vy_c = 0.0
        top5_list = []

        if models_ok and buf_fill == LIVE_SEQUENCE_LENGTH:
            sw_seq = np.array(sw_buf, dtype=np.float32)[np.newaxis]
            vy_seq = np.array(vy_buf, dtype=np.float32)[np.newaxis]
            try:
                label, conf, source, sw_c, vy_c = predict_ensemble(
                    sw_seq, vy_seq,
                    sw_model, vy_model,
                    sw_labels, vy_labels,
                    state["mode"]
                )
                top5_list = predict_top5_ensemble(
                    sw_seq, vy_seq,
                    sw_model, vy_model,
                    sw_labels, vy_labels,
                    state["mode"]
                )
            except Exception as e:
                print(f"[BiLSTM] Predict error: {e}")

        # Stable append logic
        now = time.time()
        if (label
                and conf >= CONFIDENCE_THRESHOLD
                and label == last_label
                and (now - last_time) >= APPEND_COOLDOWN_SEC):
            stable += 1
            if stable >= STABLE_FRAMES:
                state["text_buffer"] += label
                last_time = now
                stable    = 0
        else:
            stable = max(0, stable - 2)
        last_label = label

        # Encode frame for streaming
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with state["lock"]:
            state.update({
                "frame":         buf.tobytes(),
                "prediction":    label or "",
                "confidence":    round(conf * 100, 1) if conf else 0,
                "source":        source or "",
                "sw_conf":       round(sw_c * 100, 1),
                "vy_conf":       round(vy_c * 100, 1),
                "top5":          top5_list,
                "num_hands":     num_hands,
                "face_detected": face_det_ok,
                "stable_count":  stable,
                "buf_fill":      buf_fill,
            })

        time.sleep(0.01)

    cap.release()
    print("[BiLSTM] Camera released")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("home.html", algo=ALGO_NAME, color=ALGO_COLOR)


@app.route("/recognize")
def recognize():
    return render_template("recognize.html", algo=ALGO_NAME, color=ALGO_COLOR)


@app.route("/keyboard")
def keyboard():
    return render_template("keyboard.html", algo=ALGO_NAME, color=ALGO_COLOR)


@app.route("/start", methods=["POST"])
def start():
    if not state["running"]:
        state["running"]     = True
        state["text_buffer"] = ""
        threading.Thread(target=camera_loop, daemon=True).start()
    return jsonify({"status": "started"})


@app.route("/stop", methods=["POST"])
def stop():
    state["running"] = False
    return jsonify({"status": "stopped"})


@app.route("/clear", methods=["POST"])
def clear():
    state["text_buffer"] = ""
    return jsonify({"status": "cleared"})


@app.route("/mode/<mode>", methods=["POST"])
def set_mode(mode):
    m = mode.upper()
    if m in ("AUTO", "SWARAGALU", "VYANJANAGALU",
             # keep backward compat with KNN template using VOWEL/CONSONANT
             "VOWEL", "CONSONANT"):
        if m == "VOWEL":     m = "SWARAGALU"
        if m == "CONSONANT": m = "VYANJANAGALU"
        state["mode"] = m
    return jsonify({"mode": state["mode"]})


@app.route("/status")
def status():
    with state["lock"]:
        return jsonify({k: state[k] for k in [
            "prediction", "confidence", "source",
            "sw_conf", "vy_conf",
            # Keep KNN-compatible keys so existing JS still works
            "v_conf", "c_conf",
            "top5",
            "text_buffer", "num_hands", "face_detected",
            "stable_count", "mode", "running",
            "algo", "color", "buf_fill",
        ] if k in state or k in ("v_conf", "c_conf")})


@app.route("/status")
def status_fixed():
    """Override status with v_conf/c_conf aliases for template compatibility."""
    with state["lock"]:
        d = {k: state[k] for k in [
            "prediction", "confidence", "source",
            "sw_conf", "vy_conf",
            "top5", "text_buffer", "num_hands", "face_detected",
            "stable_count", "mode", "running", "algo", "color", "buf_fill",
        ]}
        d["v_conf"] = d["sw_conf"]
        d["c_conf"] = d["vy_conf"]
        return jsonify(d)


def generate_frames():
    while True:
        with state["lock"]:
            frame = state.get("frame")
        if frame:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + frame + b"\r\n")
        time.sleep(0.033)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"[BiLSTM] Server at http://localhost:{PORT}")
    app.run(host="0.0.0.0", port=PORT,
            debug=True, threaded=True, use_reloader=False)
