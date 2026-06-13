from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import librosa
import numpy as np
import tempfile
import os
import joblib

# ==============================
# 🚀 INIT APP
# ==============================
app = FastAPI()

# ==============================
# 🔓 CORS (IMPORTANT)
# ==============================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================
# 🧠 LOAD MODEL
# ==============================
try:
    model = joblib.load("model.pkl")
    print("✅ Model loaded successfully")
except:
    model = None
    print("⚠️ Model not found. Run train_model.py first.")

# ==============================
# 🎯 FEATURE EXTRACTION
# ==============================
def extract_all_features(file_path):
    y, sr = librosa.load(file_path, sr=None)

    # ---------- UI FEATURES ----------
    pitches, _ = librosa.piptrack(y=y, sr=sr)
    pitch_vals = pitches[pitches > 0]

    pitch_mean = float(np.mean(pitch_vals)) if len(pitch_vals) > 0 else 0
    pitch_std = float(np.std(pitch_vals)) if len(pitch_vals) > 0 else 0

    spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean_ui = float(np.mean(mfcc))

    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    spectral_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))

    # Pause rate
    energy = librosa.feature.rms(y=y)[0]
    silence = energy < np.mean(energy) * 0.5
    pause_rate = float(np.sum(silence) / len(energy))

    # ---------- ML FEATURES ----------
    mfcc_mean = np.mean(mfcc, axis=1)
    ml_features = np.hstack([mfcc_mean, spectral_centroid, zcr])

    # ---------- UI RESPONSE ----------
    ui_features = {
        "pitch_mean": pitch_mean,
        "pitch_std": pitch_std,
        "spectral_flatness": spectral_flatness,
        "mfcc_mean": mfcc_mean_ui,
        "pause_rate": pause_rate,
        "zcr": zcr,
        "spectral_centroid": spectral_centroid,
        "spectral_bandwidth": spectral_bandwidth
    }

    return ml_features, ui_features


# ==============================
# 🤖 MODEL PREDICTION
# ==============================
def predict(features):
    if model is None:
        return "error", 0.0

    features = np.array(features).reshape(1, -1)

    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0]

    confidence = float(max(prob))

    if pred == 1:
        return "synthetic", confidence
    else:
        return "real", confidence


# ==============================
# 📡 API ENDPOINT
# ==============================
@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    try:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await file.read())
            temp_path = tmp.name

        # Extract features
        ml_features, ui_features = extract_all_features(temp_path)

        # Debug (for hackathon demo)
        print("🔍 Features:", ui_features)

        # Predict
        prediction, confidence = predict(ml_features)

        # Cleanup
        os.remove(temp_path)

        return {
            "prediction": prediction,
            "confidence": confidence,
            "features": ui_features
        }

    except Exception as e:
        return {
            "prediction": "error",
            "confidence": 0,
            "error": str(e),
            "features": {}
        }


# ==============================
# 🧪 TEST ROUTE
# ==============================
@app.get("/")
def root():
    return {"message": "VoiceGuard AI backend running 🚀"}