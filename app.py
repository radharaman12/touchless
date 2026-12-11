"""Optional Streamlit dashboard for dataset, evaluation metrics, and single-image testing."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.collect_data import GESTURE_HINTS, count_samples
from src.gesture_recognition import GestureRecognizer

DATASET_DIR = Path("dataset")
MODEL_PATH = Path("models/gesture_cnn.keras")
METRICS_PATH = Path("models/eval_metrics.json")
CM_PATH = Path("models/confusion_matrix.png")

st.set_page_config(page_title="Virtual Mouse CNN Dashboard", layout="wide")
st.title("Virtual Mouse — 2D CNN Gesture Dashboard")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Dataset Counts")
    counts = count_samples(DATASET_DIR)
    st.table(
        [
            {"Gesture": cls, "Meaning": GESTURE_HINTS[cls], "Samples": cnt}
            for cls, cnt in counts.items()
        ]
    )

with col2:
    st.subheader("Model Evaluation")
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
        c2.metric("Macro F1", f"{m['macro_f1'] * 100:.1f}%")
        c3.metric("Latency", f"{m['mean_latency_ms']:.1f} ms")
        c4.metric("CNN FPS", f"{m['inference_fps']:.0f}")
        if CM_PATH.exists():
            st.image(str(CM_PATH), caption="Test Confusion Matrix")
    else:
        st.info("Run `.venv/bin/python -m src.evaluation` to generate test metrics.")

st.subheader("Test Single ROI Image")
uploaded = st.file_uploader("Upload a cropped hand image (PNG/JPG)", type=["png", "jpg", "jpeg"])
if uploaded is not None and MODEL_PATH.exists():
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr is not None:
        recognizer = GestureRecognizer(model_path=MODEL_PATH)
        label, conf, probs, ms = recognizer.predict_roi(bgr)
        st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), width=180)
        st.success(f"Prediction: **{label}** ({conf * 100:.1f}% confidence, {ms:.1f} ms)")
        st.bar_chart(dict(zip(recognizer.class_names, probs.tolist())))
