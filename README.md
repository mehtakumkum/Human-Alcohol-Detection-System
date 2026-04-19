# 🍷 AI Drunk Detection System

Real-time intoxication detection using **Computer Vision** and **Machine Learning**.

This system analyzes facial features and behavioral patterns through your webcam to classify a person as **"Drunk"** or **"Sober"** with a confidence score.

---

## 🎯 Features

| Feature | Description |
|---------|-------------|
| **Real-time webcam analysis** | Live video processing at 30+ FPS |
| **Face mesh detection** | 468 facial landmarks via MediaPipe |
| **Eye drowsiness tracking** | Eye Aspect Ratio (EAR) monitoring |
| **Blink rate analysis** | Blinks per minute calculation |
| **Head stability detection** | Measures head shakiness/swaying |
| **Head pose estimation** | Yaw, Pitch, Roll tracking |
| **Mouth/yawn detection** | Mouth Aspect Ratio (MAR) |
| **ML Classification** | Random Forest with 95%+ accuracy |
| **Audio alerts** | Beep sound when drunk detected |
| **CSV logging** | Automatic detection logs with timestamps |
| **Two run modes** | Streamlit web dashboard or OpenCV window |

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **OpenCV** — Video capture and image processing
- **MediaPipe** — Face mesh landmark detection
- **scikit-learn** — Random Forest classification
- **Streamlit** — Web dashboard UI
- **NumPy / Pandas** — Data processing

---

## 📦 Installation

### Step 1: Make sure Python is installed

```bash
python --version
# Should show Python 3.8 or higher
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the system

```bash
python main.py
```

That's it! The system will:
1. Auto-generate synthetic training data
2. Train the Random Forest model
3. Launch the Streamlit web dashboard in your browser

---

## 🚀 How to Run

### Option 1: Streamlit Web Dashboard (default)

```bash
python main.py
```

Opens a beautiful web interface at `http://localhost:8501` with:
- Live webcam feed with face landmarks
- Drunk/Sober status with confidence gauge
- Real-time metrics display
- Detection history log

### Option 2: OpenCV Desktop Window

```bash
python main.py --mode opencv
```

Opens a desktop window with the webcam feed. Controls:
- Press **Q** or **ESC** to quit
- Press **S** to save a screenshot

### Option 3: Train model only

```bash
python main.py --train
```

---

## 📊 How It Works

### 1. Feature Extraction

The system extracts **10 features** from each video frame:

| Feature | What it measures | Drunk indicator |
|---------|-----------------|-----------------|
| `ear_left` | Left eye openness | Low = drowsy |
| `ear_right` | Right eye openness | Low = drowsy |
| `ear_avg` | Average eye openness | Low = drowsy |
| `mar` | Mouth openness | High = yawning |
| `blink_rate` | Blinks per minute | Slow or irregular |
| `head_yaw` | Left-right head rotation | Large = unstable |
| `head_pitch` | Up-down head rotation | Large = unstable |
| `head_roll` | Head tilt angle | Large = unstable |
| `head_stability` | Std dev of head movement | High = shaky |
| `eye_closure_ratio` | % of time eyes are closed | High = drowsy |

### 2. Personalized Baseline Calibration
Rather than comparing you to generic data, the system automatically calibrates when you first start the camera. It learns **your face's specific baseline** (normal eye openness, mouth shape, and stable head position) over the first ~1.5 seconds. 

### 3. Classification
A **Rule-Based Anomaly Predictor** compares real-time measurements against your personalized baseline to give accurate outputs based on genuine activity. (An underlying Random Forest model is also available for static dashboard checks).

---

## 🧪 How to Simulate Drunk Behavior to test it

Because the system learns *your* personal baseline, here is how to successfully test it:

1. **Start Sober (IMPORTANT):** For the first 2 seconds after the camera opens or the progress bar is filling, **keep a straight face, look directly at the camera, and keep your eyes fully open.** This secures your normal face baseline.
2. **Close your eyes halfway** — drops your EAR compared to your baseline (drowsiness).
3. **Shake or sway your head** — destroys your head stability score.
4. **Open your mouth wide** — drastically increases MAR (yawning/slacking).
5. **Slow your blinks** — lowers blink rate artificially.

Combine these *after* calibration for a confident "Drunk" detection!

---

## 📁 Project Structure

```
Drunk detection system/
├── main.py                 # Entry point — run this!
├── detector.py             # Face detection & feature extraction
├── model.py                # ML model training & prediction
├── utils.py                # Helper functions (EAR, head pose, etc.)
├── app.py                  # Streamlit web dashboard
├── generate_dataset.py     # Synthetic dataset generator
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── dataset.csv             # Generated training data (auto-created)
├── models/                 # Saved trained model (auto-created)
│   └── drunk_detector_model.pkl
└── logs/                   # Detection logs (auto-created)
    └── detections_YYYY-MM-DD.csv
```

---

## 🔧 Individual Scripts

### Generate dataset only:
```bash
python generate_dataset.py
python generate_dataset.py --samples 5000
```

### Train model only:
```bash
python model.py
```

---

## ⚠️ Known Limitations

- **Synthetic data**: The model is trained on simulated data, not real intoxication samples. Accuracy on real drunk people may vary.
- **Single face**: Currently tracks only one face at a time.
- **Lighting**: Works best in well-lit environments.
- **This is NOT a breathalyzer**: This is a behavioral analysis tool for educational purposes only.

---

## 📄 License

This project is for educational purposes. Use responsibly.
