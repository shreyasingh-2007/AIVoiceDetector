import os
import numpy as np
import librosa
import joblib
from sklearn.ensemble import RandomForestClassifier

REAL_PATH = "dataset/real"
FAKE_PATH = "dataset/synthetic"

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)

    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    return np.hstack([mfcc_mean, spectral_centroid, zcr])

X = []
y = []

# REAL = 0
for file in os.listdir(REAL_PATH):
    path = os.path.join(REAL_PATH, file)
    X.append(extract_features(path))
    y.append(0)

# FAKE = 1
for file in os.listdir(FAKE_PATH):
    path = os.path.join(FAKE_PATH, file)
    X.append(extract_features(path))
    y.append(1)

X = np.array(X)
y = np.array(y)

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("✅ Model trained successfully!")