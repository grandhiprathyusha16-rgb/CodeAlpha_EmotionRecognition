import os
import librosa
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dataset path
dataset_path = "dataset"

# Features and labels
X = []
y = []

# Emotion mapping
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

print("Loading dataset...")

# Read all audio files
for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".wav"):
            try:
                emotion_code = file.split("-")[2]

                if emotion_code not in emotion_map:
                    continue

                emotion = emotion_map[emotion_code]

                file_path = os.path.join(root, file)

                # Load audio
                audio, sr = librosa.load(
                    file_path,
                    sr=None,
                    duration=3
                )

                # Extract MFCC features
                mfcc = librosa.feature.mfcc(
                    y=audio,
                    sr=sr,
                    n_mfcc=60
                )

                feature = np.mean(mfcc.T, axis=0)

                X.append(feature)
                y.append(emotion)

            except Exception as e:
                print(f"Error processing {file}: {e}")

X = np.array(X)

print(f"Total Samples: {len(X)}")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Random Forest Model
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=20,
    random_state=42
)

print("Training model...")

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(model, "models/emotion_model.pkl")

print("Model saved successfully!")