from flask import Flask, render_template, request
import librosa
import numpy as np
import joblib
import os

app = Flask(__name__)

model = joblib.load("models/emotion_model.pkl")

emotion_emojis = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "fearful": "😨",
    "disgust": "🤢",
    "surprised": "😲",
    "neutral": "😐",
    "calm": "😌"
}

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":

        audio_file = request.files["audio"]

        filepath = "temp.wav"
        audio_file.save(filepath)

        audio, sr = librosa.load(filepath, sr=None, duration=3)

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=60
        )

        feature = np.mean(mfcc.T, axis=0).reshape(1, -1)

        emotion = model.predict(feature)[0]

        prediction = f"{emotion} {emotion_emojis.get(emotion,'')}"

        os.remove(filepath)

    return render_template(
        "index.html",
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)