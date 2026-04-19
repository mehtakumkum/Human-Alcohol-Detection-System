"""
detector.py — Face Landmark Detection + Feature Extraction.

Uses MediaPipe FaceLandmarker (Tasks API — compatible with mediapipe >= 0.10)
to detect and track facial features in real-time.

Extracts: EAR, MAR, head pose, head stability, blink rate, eye closure ratio.
"""

import collections
import time
import os
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from utils import compute_ear, compute_mar, compute_head_pose, normalize_angle


# ──────────────────────────────────────────────
#  Model Download
# ──────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
LANDMARKER_MODEL = os.path.join(MODEL_DIR, "face_landmarker.task")
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def _ensure_model():
    """Download the face landmarker .task model file if not already present."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(LANDMARKER_MODEL):
        print("[DL] Downloading MediaPipe face landmarker model (~29 MB)...")
        urllib.request.urlretrieve(LANDMARKER_URL, LANDMARKER_MODEL)
        print("[OK] Face landmarker model downloaded.")


# ──────────────────────────────────────────────
#  Landmark Indices  (same as old Face Mesh 468-point model)
# ──────────────────────────────────────────────

LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]
MOUTH_IDX     = [61,  37,  267, 291, 405, 181]

EAR_THRESHOLD = 0.21

# Simplified face outline for drawing
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
    176, 149, 150, 136, 172, 58,  132, 93,  234, 127,
    162, 21,  54,  103, 67,  109, 10,
]


# ──────────────────────────────────────────────
#  Adapter: make new API landmarks look like old API
# ──────────────────────────────────────────────

class _LandmarkAdapter:
    """
    Wraps the Tasks API landmark list so that compute_head_pose() (which
    expects face_landmarks.landmark[idx].x/.y) still works unchanged.
    """
    def __init__(self, landmarks):
        self.landmark = landmarks   # list of NormalizedLandmark with .x .y .z


# ──────────────────────────────────────────────
#  DrunknessDetector
# ──────────────────────────────────────────────

class DrunknessDetector:
    """
    Real-time face analysis and feature extraction for drunk detection.

    Usage:
        detector = DrunknessDetector()
        features, annotated_frame = detector.process_frame(frame)
    """

    def __init__(self, buffer_size=30):
        # Download model if needed
        _ensure_model()

        # Build the FaceLandmarker
        base_options = mp_python.BaseOptions(model_asset_path=LANDMARKER_MODEL)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)

        # Rolling buffers for temporal features
        self.buffer_size = buffer_size
        self.ear_buffer       = collections.deque(maxlen=buffer_size)
        self.head_yaw_buffer  = collections.deque(maxlen=buffer_size)
        self.head_pitch_buffer = collections.deque(maxlen=buffer_size)
        self.head_roll_buffer = collections.deque(maxlen=buffer_size)
        self.blink_timestamps = collections.deque(maxlen=50)

        # Blink state
        self.blink_in_progress = False
        self.start_time = time.time()

        # ── Calibration ──────────────────────────────────────────────────────
        # We collect the user's sober baseline from the first N frames so that
        # later scoring compares against THEIR normal, not a population average.
        self._cal_frames  = []
        self._cal_target  = 45          # ~1.5 s at 30 fps
        self.is_calibrated = False
        self.baseline      = {}         # filled after calibration completes

    # ── Private helpers ──────────────────────────────────────────────────

    @property
    def calibration_progress(self):
        """0.0 → 1.0 progress toward completed calibration."""
        if self.is_calibrated:
            return 1.0
        if self._cal_target == 0:
            return 0.0
        return min(len(self._cal_frames) / self._cal_target, 1.0)

    def _calibrate(self, features):
        """Accumulate baseline measurements. Sets is_calibrated when ready."""
        if self.is_calibrated:
            return
        self._cal_frames.append({
            k: float(v) for k, v in features.items()
        })
        if len(self._cal_frames) >= self._cal_target:
            cal_keys = ['ear_avg', 'ear_left', 'ear_right',
                        'mar', 'head_yaw', 'head_pitch', 'head_roll']
            self.baseline = {
                k: float(np.mean([f[k] for f in self._cal_frames]))
                for k in cal_keys
            }
            self.is_calibrated = True
            print(f"[CAL] Baseline set: {self.baseline}")

    def _pts(self, landmarks, indices, w, h):
        """Extract pixel (x, y) tuples for given landmark indices."""
        return [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]

    def _detect_blink(self, ear_avg):
        if ear_avg < EAR_THRESHOLD and not self.blink_in_progress:
            self.blink_in_progress = True
        elif ear_avg >= EAR_THRESHOLD and self.blink_in_progress:
            self.blink_in_progress = False
            self.blink_timestamps.append(time.time())

    def _blink_rate(self):
        now = time.time()
        recent = [t for t in self.blink_timestamps if now - t <= 10.0]
        return len(recent) * 6.0   # extrapolate 10 s window → per minute

    def _eye_closure_ratio(self):
        if not self.ear_buffer:
            return 0.0
        return sum(1 for e in self.ear_buffer if e < EAR_THRESHOLD) / len(self.ear_buffer)

    def _head_stability(self):
        if len(self.head_yaw_buffer) < 5:
            return 0.0
        return (
            np.std(list(self.head_yaw_buffer)) +
            np.std(list(self.head_pitch_buffer)) +
            np.std(list(self.head_roll_buffer))
        ) / 3.0

    # ── Drawing ──────────────────────────────────────────────────────────

    def _draw_mesh(self, frame, landmarks, w, h):
        """Draw a lightweight face mesh using cv2 lines."""
        # Face oval
        oval = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                for i in FACE_OVAL_IDX]
        for a, b in zip(oval, oval[1:]):
            cv2.line(frame, a, b, (0, 200, 100), 1)

        # Eyes
        for eye_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
            pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                   for i in eye_idx]
            for k in range(len(pts)):
                cv2.line(frame, pts[k], pts[(k + 1) % len(pts)], (255, 100, 50), 1)

        # Mouth (outer loop)
        mouth_loop = [61, 37, 267, 291, 405, 321, 375, 291, 61]
        mpts = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                for i in mouth_loop]
        for a, b in zip(mpts, mpts[1:]):
            cv2.line(frame, a, b, (100, 100, 255), 1)

    # ── Main entry point ─────────────────────────────────────────────────

    def process_frame(self, frame):
        """
        Process one BGR video frame.

        Returns:
            features (dict | None), annotated_frame (np.ndarray)
        """
        h, w, _ = frame.shape
        annotated = frame.copy()

        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks:
            cv2.putText(
                annotated, "No face detected", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
            )
            return None, annotated

        landmarks = result.face_landmarks[0]   # list of NormalizedLandmark

        # Draw mesh
        self._draw_mesh(annotated, landmarks, w, h)

        # ── EAR ──
        left_eye_pts  = self._pts(landmarks, LEFT_EYE_IDX,  w, h)
        right_eye_pts = self._pts(landmarks, RIGHT_EYE_IDX, w, h)
        ear_left  = compute_ear(left_eye_pts)
        ear_right = compute_ear(right_eye_pts)
        ear_avg   = (ear_left + ear_right) / 2.0

        # ── MAR ──
        mouth_pts = self._pts(landmarks, MOUTH_IDX, w, h)
        mar = compute_mar(mouth_pts)

        # ── Head pose (adapter makes it compatible with existing util) ──
        adapter = _LandmarkAdapter(landmarks)
        yaw, pitch, roll = compute_head_pose(adapter, w, h)
        yaw   = normalize_angle(yaw)
        pitch = normalize_angle(pitch)
        roll  = normalize_angle(roll)

        # ── Update buffers ──
        self.ear_buffer.append(ear_avg)
        self.head_yaw_buffer.append(yaw)
        self.head_pitch_buffer.append(pitch)
        self.head_roll_buffer.append(roll)

        self._detect_blink(ear_avg)

        # ── Features ──
        # (assembled below; calibration runs AFTER features dict is built)
        features = {
            "ear_left":          ear_left,
            "ear_right":         ear_right,
            "ear_avg":           ear_avg,
            "mar":               mar,
            "blink_rate":        self._blink_rate(),
            "head_yaw":          abs(yaw),
            "head_pitch":        abs(pitch),
            "head_roll":         abs(roll),
            "head_stability":    self._head_stability(),
            "eye_closure_ratio": self._eye_closure_ratio(),
        }

        # Feed calibration accumulator
        self._calibrate(features)

        # ── Face bounding box ──
        n = min(468, len(landmarks))
        xs = [landmarks[i].x * w for i in range(n)]
        ys = [landmarks[i].y * h for i in range(n)]
        pad = 20
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(w, int(max(xs)) + pad)
        y2 = min(h, int(max(ys)) + pad)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        return features, annotated

    def release(self):
        """Release MediaPipe resources."""
        self.landmarker.close()
