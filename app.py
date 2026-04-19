"""
app.py — Streamlit Web Dashboard for Drunk Detection System.

Provides a real-time web interface with:
  - Live webcam feed via st.camera_input (non-blocking, Streamlit-native)
  - Drunk/Sober prediction with confidence display
  - Live feature metrics display
  - Detection history log
  - Train model button

Usage:
    streamlit run app.py
"""

import os
import time
import threading
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from detector import DrunknessDetector
from model import load_model, predict, predict_static_image, train_model, FEATURE_NAMES, MODEL_PATH
from utils import log_detection, play_alert, LOG_DIR


# ──────────────────────────────────────────────
#  Page Configuration
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="🍷 Drunk Detection System",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
#  Custom CSS
# ──────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }
    .main-header {
        text-align: center;
        padding: 1rem 0 0.2rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
    }
    .sub-header {
        text-align: center;
        color: #a0a0b0;
        font-size: 1.0rem;
        margin-bottom: 1.5rem;
    }
    .status-card {
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .status-sober {
        background: linear-gradient(135deg,rgba(0,200,83,0.2),rgba(0,150,60,0.1));
        border: 2px solid rgba(0,200,83,0.5);
    }
    .status-drunk {
        background: linear-gradient(135deg,rgba(255,23,68,0.25),rgba(200,0,40,0.1));
        border: 2px solid rgba(255,23,68,0.6);
        animation: pulse 1.5s infinite;
    }
    .status-idle {
        background: linear-gradient(135deg,rgba(100,100,150,0.2),rgba(80,80,120,0.1));
        border: 2px solid rgba(100,100,150,0.3);
    }
    @keyframes pulse {
        0%,100%{box-shadow:0 0 15px rgba(255,23,68,0.3);}
        50%{box-shadow:0 0 35px rgba(255,23,68,0.7);}
    }
    .status-label{font-size:2rem;font-weight:700;margin:0;}
    .confidence-text{font-size:1.1rem;margin-top:0.4rem;}
    .metric-card{
        background:rgba(255,255,255,0.05);
        border:1px solid rgba(255,255,255,0.1);
        border-radius:12px;padding:0.8rem;
        text-align:center;margin-bottom:0.6rem;
    }
    .metric-value{font-size:1.5rem;font-weight:700;color:#667eea;}
    .metric-label{font-size:0.8rem;color:#888;margin-top:0.2rem;}
    [data-testid="stSidebar"]{background:rgba(15,12,41,0.97);}
    #MainMenu{visibility:hidden;}
    footer{visibility:hidden;}
    header{visibility:hidden;}
    /* Make camera input label hidden but keep widget */
    [data-testid="stCameraInput"] label{display:none;}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
#  Session State Initialization
# ──────────────────────────────────────────────

def _init_state():
    defaults = {
        "detector": None,
        "model": None,
        "detection_log": [],
        "last_alert_time": 0,
        "last_label": "Ready",
        "last_confidence": 0.0,
        "last_features": None,
        "frame_count": 0,
        "detection_active": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────

def get_detector():
    if st.session_state.detector is None:
        st.session_state.detector = DrunknessDetector(buffer_size=30)
    return st.session_state.detector


def get_model():
    if st.session_state.model is None:
        if os.path.exists(MODEL_PATH):
            st.session_state.model = load_model()
    return st.session_state.model


# ──────────────────────────────────────────────
#  Sidebar
# ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Controls")

    model_exists = os.path.exists(MODEL_PATH)
    if model_exists:
        st.success("✅ Model is ready")
    else:
        st.warning("⚠️ No trained model found")

    if st.button("🧠 Train / Re-train Model", use_container_width=True):  # noqa: deprecated param kept for older streamlit versions
        with st.spinner("Training model on synthetic dataset…"):
            m = train_model()
            st.session_state.model = m
        st.success("✅ Model trained and loaded!")
        st.rerun()

    st.markdown("---")
    st.markdown("## 🎯 Settings")
    confidence_threshold = st.slider(
        "Drunk Confidence Threshold", 0.40, 0.95, 0.55, 0.05,
        help="Minimum model confidence to display DRUNK status"
    )
    enable_alerts  = st.checkbox("🔊 Enable Audio Alerts", value=True)
    enable_logging = st.checkbox("📝 Enable Logging", value=True)
    alert_cooldown = st.slider("Alert Cooldown (sec)", 1, 30, 5)

    st.markdown("---")
    st.markdown("## 📋 Feature Guide")
    st.markdown("""
| Feature | Meaning |
|---------|---------|
| **EAR** | Eye openness (low = drowsy) |
| **MAR** | Mouth openness (high = yawning) |
| **Blink Rate** | Blinks per minute |
| **Head Stability** | Head shakiness |
| **Eye Closure** | % frames eyes closed |
""")

    # Reset detector button
    st.markdown("---")
    if st.button("🔄 Reset Detector", use_container_width=True):  # noqa
        if st.session_state.detector:
            try:
                st.session_state.detector.release()
            except Exception:
                pass
        st.session_state.detector = None
        st.session_state.detection_log = []
        st.session_state.last_label = "Ready"
        st.session_state.last_confidence = 0.0
        st.session_state.last_features = None
        st.session_state.frame_count = 0
        st.rerun()


# ──────────────────────────────────────────────
#  Main Layout
# ──────────────────────────────────────────────

st.markdown('<h1 class="main-header">🍷 AI Drunk Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Real-time intoxication detection using Computer Vision &amp; Machine Learning</p>', unsafe_allow_html=True)

# Check model availability first
model = get_model()
if model is None:
    st.error("⚠️ **No trained model found.**  \nClick **'Train / Re-train Model'** in the sidebar to create one.")
    st.stop()

col_cam, col_right = st.columns([3, 2])

with col_cam:
    st.markdown("#### Input Source")
    input_source = st.radio("Choose Input:", ["📷 Live Camera", "📁 Upload Photo"], horizontal=True, label_visibility="collapsed")
    
    st.caption("Provide an image to analyze. Each captured or uploaded photo is analyzed instantly.")
    
    # Input widget
    image_data = None
    if input_source == "📷 Live Camera":
        image_data = st.camera_input("camera", key="cam_input", label_visibility="hidden")
    else:
        image_data = st.file_uploader("Upload an image containing a face", type=["jpg", "jpeg", "png"])
        
    annotated_placeholder = st.empty()

with col_right:
    status_placeholder  = st.empty()
    metrics_placeholder = st.empty()

st.markdown("---")
st.markdown("### 📊 Detection Log")
log_placeholder = st.empty()


# ──────────────────────────────────────────────
#  Show idle status when no frame yet
# ──────────────────────────────────────────────

def show_idle_status():
    status_placeholder.markdown("""
    <div class="status-card status-idle">
        <p style="font-size:2.5rem;margin:0">🎥</p>
        <p class="status-label" style="color:#999">Waiting…</p>
        <p class="confidence-text" style="color:#666">
            Provide a photo to start
        </p>
    </div>
    """, unsafe_allow_html=True)

def show_no_face_status():
    status_placeholder.markdown("""
    <div class="status-card status-idle">
        <p style="font-size:2.5rem;margin:0">👤</p>
        <p class="status-label" style="color:#aaa">No Face Detected</p>
        <p class="confidence-text" style="color:#666">
            Position your face clearly in frame
        </p>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
#  Process each capture/upload
# ──────────────────────────────────────────────

if image_data is not None:
    # Decode the uploaded JPEG/PNG into a numpy BGR frame
    file_bytes = np.asarray(bytearray(image_data.read()), dtype=np.uint8)
    frame_bgr  = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if frame_bgr is None:
        st.error("❌ Could not decode camera image.")
        show_idle_status()
        st.stop()

    # Get / initialize detector
    detector = get_detector()

    # Run detection
    features, annotated_frame = detector.process_frame(frame_bgr)

    # Show annotated frame (BGR → RGB)
    annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    annotated_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)  # noqa

    if features is not None:
        # ── Predict ──
        if input_source == "📁 Upload Photo":
            # Real biological facial cues ignoring movement entirely
            label, confidence = predict_static_image(features)
        else:
            # Fallback to model/calibration for live tracking if applicable
            label, confidence = predict(model, features)

        # Apply confidence threshold
        if label == "Drunk" and confidence < confidence_threshold:
            # Below threshold → treat as Sober
            display_label = "Sober"
            display_confidence = 1.0 - confidence
            status_class = "status-sober"
            status_emoji = "✅"
            status_color = "#00c853"
        elif label == "Drunk":
            display_label = "Drunk"
            display_confidence = confidence
            status_class = "status-drunk"
            status_emoji = "🚨"
            status_color = "#ff1744"
        else:
            display_label = "Sober"
            display_confidence = confidence
            status_class = "status-sober"
            status_emoji = "✅"
            status_color = "#00c853"

        # ── Status card ──
        status_placeholder.markdown(f"""
        <div class="status-card {status_class}">
            <p style="font-size:2.5rem;margin:0">{status_emoji}</p>
            <p class="status-label" style="color:{status_color}">{display_label}</p>
            <p class="confidence-text" style="color:{status_color}">
                Confidence: {display_confidence:.1%}
            </p>
        </div>
        """, unsafe_allow_html=True)

        # ── Metrics ──
        metrics_placeholder.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{features['ear_avg']:.3f}</div>
            <div class="metric-label">👁️ Eye Aspect Ratio</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{features['mar']:.3f}</div>
            <div class="metric-label">👄 Mouth Aspect Ratio</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{features['blink_rate']:.0f}/min</div>
            <div class="metric-label">💧 Blink Rate</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{features['head_stability']:.2f}</div>
            <div class="metric-label">🔄 Head Stability</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{features['eye_closure_ratio']:.1%}</div>
            <div class="metric-label">😴 Eye Closure Ratio</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{features['head_yaw']:.1f}°</div>
            <div class="metric-label">↔️ Head Yaw</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Alert ──
        now = time.time()
        if (display_label == "Drunk" and enable_alerts and
                now - st.session_state.last_alert_time > alert_cooldown):
            st.session_state.last_alert_time = now
            threading.Thread(target=play_alert, daemon=True).start()

        # ── Log ──
        st.session_state.frame_count += 1
        if enable_logging:
            log_detection(display_label, display_confidence, features)
            st.session_state.detection_log.append({
                "Time":           datetime.now().strftime("%H:%M:%S"),
                "Status":         display_label,
                "Confidence":     f"{display_confidence:.1%}",
                "EAR":            f"{features['ear_avg']:.3f}",
                "MAR":            f"{features['mar']:.3f}",
                "Head Stability": f"{features['head_stability']:.2f}",
            })
            st.session_state.detection_log = st.session_state.detection_log[-20:]

        # ── Draw result on annotated frame ──
        color_bgr = (0, 0, 220) if display_label == "Drunk" else (0, 200, 60)
        cv2.putText(
            annotated_frame,
            f"{display_label}: {display_confidence:.1%}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.1, color_bgr, 3,
        )
        annotated_placeholder.image(
            cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width=640,
        )

    else:
        show_no_face_status()
        metrics_placeholder.empty()

else:
    # No image captured yet
    show_idle_status()
    metrics_placeholder.empty()


# ──────────────────────────────────────────────
#  Detection Log Table
# ──────────────────────────────────────────────

if st.session_state.detection_log:
    log_df = pd.DataFrame(st.session_state.detection_log)
    log_placeholder.dataframe(log_df, use_container_width=True, hide_index=True)  # noqa
else:
    log_placeholder.info("📋 Detection log will appear here after each analysis.")
