"""
main.py — Entry Point for the Drunk Detection System.

This script handles everything:
  1. Auto-trains the model if none exists
  2. Launches either the Streamlit dashboard or OpenCV-only mode

Usage:
    python main.py                  → Launches Streamlit web dashboard
    python main.py --mode opencv    → Launches OpenCV window (no browser)
    python main.py --train          → Only train the model, then exit
"""

import os
import sys
import argparse
import subprocess
import time
from datetime import datetime

import cv2
import numpy as np


def ensure_model():
    """Make sure a trained model exists. Train one if not."""
    from model import MODEL_PATH, train_model
    
    if not os.path.exists(MODEL_PATH):
        print("\n[!] No trained model found. Training now...")
        print("=" * 60)
        train_model()
        print("=" * 60)
        print("[OK] Model ready!\n")
    else:
        print("[OK] Trained model found.")


def run_streamlit():
    """Launch the Streamlit web dashboard."""
    print("\n[>>] Launching Streamlit Dashboard...")
    print("   The app will open in your browser automatically.")
    print("   If it doesn't, go to: http://localhost:8501")
    print("   Press Ctrl+C to stop.\n")
    
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", app_path,
        "--browser.gatherUsageStats", "false",
    ])


def run_opencv():
    """
    Run the drunk detection system using a plain OpenCV window.
    No browser needed — displays the video feed in a desktop window.
    
    Controls:
        Q / ESC : Quit
        S       : Screenshot
    """
    from detector import DrunknessDetector
    from model import load_model, predict_realtime
    from utils import play_alert, log_detection
    import threading
    
    print("\n[CAM] Starting OpenCV Detection Mode...")
    print("   Press 'Q' or ESC to quit.")
    print("   Press 'S' to save a screenshot.\n")
    
    # Load model
    model = load_model()
    if model is None:
        print("[ERR] Cannot start without a trained model.")
        return
    
    # Initialize detector
    detector = DrunknessDetector(buffer_size=30)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERR] Cannot access webcam. Check your camera connection.")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    last_alert_time = 0
    alert_cooldown = 5  # seconds
    frame_count = 0
    fps_time = time.time()
    fps = 0
    
    print("[OK] System running. Show your face to the camera.\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Failed to read frame.")
            break
        
        frame_count += 1
        
        # Calculate FPS
        if time.time() - fps_time >= 1.0:
            fps = frame_count / (time.time() - fps_time)
            frame_count = 0
            fps_time = time.time()
        
        # Process frame
        features, annotated_frame = detector.process_frame(frame)
        
        if features is not None:
            if not detector.is_calibrated:
                # Still calibrating...
                progress = int(detector.calibration_progress * 100)
                cv2.rectangle(annotated_frame, (10, 10), (500, 85), (0, 100, 200), -1)
                cv2.rectangle(annotated_frame, (10, 10), (500, 85), (0, 160, 255), 2)
                cv2.putText(
                    annotated_frame,
                    f"Calibrating Sober State... {progress}%",
                    (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                )
            else:
                # Predict using baseline-aware realtime prediction
                label, confidence = predict_realtime(features, detector.baseline)
                
                # Colors
                if label == "Drunk" and confidence >= 0.5:
                    box_color = (0, 0, 255)      # Red
                    text_color = (255, 255, 255)
                    bg_color = (0, 0, 180)
                else:
                    label = "Sober"
                    confidence = max(confidence, 1 - confidence)
                    box_color = (0, 255, 0)       # Green
                    text_color = (255, 255, 255)
                    bg_color = (0, 140, 0)
                
                # Draw status banner
                cv2.rectangle(annotated_frame, (10, 10), (380, 85), bg_color, -1)
                cv2.rectangle(annotated_frame, (10, 10), (380, 85), box_color, 2)
                cv2.putText(
                    annotated_frame,
                    f"{label}: {confidence:.1%}",
                    (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, text_color, 3,
                )
            
            # Draw feature info
            y_offset = 110
            info_items = [
                f"EAR: {features['ear_avg']:.3f}",
                f"MAR: {features['mar']:.3f}",
                f"Blinks: {features['blink_rate']:.0f}/min",
                f"Head Stability: {features['head_stability']:.2f}",
                f"Eye Closure: {features['eye_closure_ratio']:.1%}",
            ]
            for text in info_items:
                cv2.putText(
                    annotated_frame, text, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 1,
                )
                y_offset += 25
            
            # Alert & logs
            now = time.time()
            if detector.is_calibrated and label == "Drunk" and now - last_alert_time > alert_cooldown:
                last_alert_time = now
                threading.Thread(target=play_alert, daemon=True).start()
            
            # Log every second
            if detector.is_calibrated and frame_count % 30 == 0:
                log_detection(label, confidence, features)
        
        # Draw FPS
        cv2.putText(
            annotated_frame, f"FPS: {fps:.0f}",
            (annotated_frame.shape[1] - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
        )
        
        # Show frame
        cv2.imshow("Drunk Detection System", annotated_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # Q or ESC
            print("\n[>>] Shutting down...")
            break
        elif key == ord('s'):  # Screenshot
            filename = f"screenshot_{datetime.now().strftime('%H%M%S')}.png"
            cv2.imwrite(filename, annotated_frame)
            print(f"[CAM] Screenshot saved: {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    detector.release()
    print("[OK] System stopped.")


def main():
    parser = argparse.ArgumentParser(
        description="🍷 AI Drunk Detection System",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode", type=str, default="streamlit",
        choices=["streamlit", "opencv"],
        help="Run mode:\n"
             "  streamlit  → Web dashboard (default)\n"
             "  opencv     → Desktop OpenCV window",
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Only train the model, then exit.",
    )
    args = parser.parse_args()
    
    print("=" * 60)
    print("  AI Drunk Detection System")
    print("  Real-time intoxication detection using")
    print("  Computer Vision & Machine Learning")
    print("=" * 60)
    
    # Ensure model is trained
    ensure_model()
    
    if args.train:
        print("\n[OK] Model training complete. Exiting.")
        return
    
    # Run selected mode
    if args.mode == "streamlit":
        run_streamlit()
    else:
        run_opencv()


if __name__ == "__main__":
    main()
