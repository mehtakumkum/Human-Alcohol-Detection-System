"""
utils.py — Helper functions for the Drunk Detection System.

Provides:
  - Eye Aspect Ratio (EAR) calculation
  - Mouth Aspect Ratio (MAR) calculation
  - Head pose estimation (yaw, pitch, roll)
  - Alert sound playback
  - CSV logging of detections
"""

import os
import math
import csv
import winsound
from datetime import datetime

import numpy as np


# ──────────────────────────────────────────────
#  Eye Aspect Ratio (EAR)
# ──────────────────────────────────────────────

def compute_ear(eye_landmarks):
    """
    Compute the Eye Aspect Ratio (EAR) for one eye.
    
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    
    When the eye is open, EAR is high (~0.25-0.35).
    When the eye is closed, EAR drops close to 0.
    
    Args:
        eye_landmarks: list of 6 (x, y) tuples representing eye keypoints
                       in order: [outer_corner, upper1, upper2, inner_corner, lower1, lower2]
    
    Returns:
        float: EAR value
    """
    if len(eye_landmarks) < 6:
        return 0.3  # default open-eye value
    
    p1, p2, p3, p4, p5, p6 = eye_landmarks[:6]
    
    # Vertical distances
    vertical_1 = math.dist(p2, p6)
    vertical_2 = math.dist(p3, p5)
    
    # Horizontal distance
    horizontal = math.dist(p1, p4)
    
    if horizontal == 0:
        return 0.3
    
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


# ──────────────────────────────────────────────
#  Mouth Aspect Ratio (MAR)
# ──────────────────────────────────────────────

def compute_mar(mouth_landmarks):
    """
    Compute the Mouth Aspect Ratio (MAR).
    
    Similar to EAR, but for the mouth. High MAR indicates yawning.
    
    Args:
        mouth_landmarks: list of (x, y) tuples for mouth keypoints
                         [left, top1, top2, right, bottom1, bottom2]
    
    Returns:
        float: MAR value
    """
    if len(mouth_landmarks) < 6:
        return 0.0
    
    p1, p2, p3, p4, p5, p6 = mouth_landmarks[:6]
    
    vertical_1 = math.dist(p2, p6)
    vertical_2 = math.dist(p3, p5)
    horizontal = math.dist(p1, p4)
    
    if horizontal == 0:
        return 0.0
    
    mar = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return mar


# ──────────────────────────────────────────────
#  Head Pose Estimation
# ──────────────────────────────────────────────

def compute_head_pose(face_landmarks, frame_width, frame_height):
    """
    Estimate head pose (yaw, pitch, roll) from MediaPipe face landmarks.
    
    Uses 6 key facial landmarks and solvePnP to compute 3D head rotation.
    
    Args:
        face_landmarks: MediaPipe face landmarks object
        frame_width: int, width of the video frame
        frame_height: int, height of the video frame
    
    Returns:
        tuple: (yaw, pitch, roll) in degrees
    """
    import cv2
    
    # Key landmark indices from MediaPipe Face Mesh (468 landmarks)
    # nose_tip=1, chin=152, left_eye_corner=33, right_eye_corner=263,
    # left_mouth_corner=61, right_mouth_corner=291
    key_indices = [1, 152, 33, 263, 61, 291]
    
    # 3D model points (approximate face geometry)
    model_points = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye corner
        (225.0, 170.0, -135.0),   # Right eye corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ], dtype=np.float64)
    
    # 2D image points from face landmarks
    image_points = []
    for idx in key_indices:
        lm = face_landmarks.landmark[idx]
        x = lm.x * frame_width
        y = lm.y * frame_height
        image_points.append((x, y))
    
    image_points = np.array(image_points, dtype=np.float64)
    
    # Camera intrinsic parameters (approximation)
    focal_length = frame_width
    center = (frame_width / 2, frame_height / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    
    # Solve for rotation and translation vectors
    success, rotation_vec, translation_vec = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if not success:
        return (0.0, 0.0, 0.0)
    
    # Convert rotation vector to rotation matrix, then extract angles
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    pose_mat = np.hstack((rotation_mat, translation_vec))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(
        np.vstack((pose_mat, [0, 0, 0, 1]))[:3]
    )
    
    pitch = euler_angles[0, 0]
    yaw = euler_angles[1, 0]
    roll = euler_angles[2, 0]
    
    return (float(yaw), float(pitch), float(roll))


# ──────────────────────────────────────────────
#  Distance helper
# ──────────────────────────────────────────────

def landmark_distance(lm1, lm2):
    """Euclidean distance between two MediaPipe landmark points."""
    return math.sqrt(
        (lm1.x - lm2.x) ** 2 +
        (lm1.y - lm2.y) ** 2 +
        (lm1.z - lm2.z) ** 2
    )


# ──────────────────────────────────────────────
#  Alert Sound
# ──────────────────────────────────────────────

def play_alert():
    """
    Play a warning beep sound when drunk behavior is detected.
    Uses Windows built-in beep (works on any Windows machine).
    """
    try:
        # Frequency 1000 Hz, duration 500 ms
        winsound.Beep(1000, 500)
    except Exception:
        # Fallback: print alert to console
        print("[ALERT] Drunk behavior detected!")


# ──────────────────────────────────────────────
#  Detection Logger
# ──────────────────────────────────────────────

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")


def log_detection(label, confidence, features=None):
    """
    Log a detection event to a CSV file.
    
    Creates a new CSV file per day in the logs/ directory.
    
    Args:
        label: str, "Drunk" or "Sober"
        confidence: float, prediction confidence (0-1)
        features: dict, optional feature values to log
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = os.path.join(LOG_DIR, f"detections_{today}.csv")
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Build row
    row = {
        "timestamp": timestamp,
        "label": label,
        "confidence": f"{confidence:.4f}",
    }
    if features:
        row.update({k: f"{v:.4f}" for k, v in features.items()})
    
    # Write header if new file
    file_exists = os.path.exists(log_file)
    
    with open(log_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ──────────────────────────────────────────────
#  Feature Normalization
# ──────────────────────────────────────────────

def normalize_angle(angle):
    """Normalize an angle to the range [-180, 180]."""
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle
