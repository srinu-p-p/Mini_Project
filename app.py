import gradio as gr
import numpy as np
import librosa
import joblib
import os

# ===============================
# LOAD MODEL + LABELS
# ===============================
model_path = "ExtraTrees_Bagging.pkl.gz"

if not os.path.exists(model_path):
    raise Exception("Model file not found. Train model first.")

model = joblib.load(model_path)
categories = list(np.load("labels.npy", allow_pickle=True))


# ===============================
# FEATURE EXTRACTION
# ===============================
def extract_audio_features(audio, sr):
    try:
        if audio is None or len(audio) < 512:
            return None

        audio = np.nan_to_num(audio)

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=20)
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sr, n_bands=3)
        zcr = librosa.feature.zero_crossing_rate(y=audio)
        rms = librosa.feature.rms(y=audio)

        features = np.hstack([
            np.mean(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.mean(mel, axis=1),
            np.mean(contrast, axis=1),
            np.mean(zcr),
            np.mean(rms)
        ])

        return features.reshape(1, -1)

    except:
        return None


# ===============================
# PREDICTION FUNCTION
# ===============================
def predict_audio(file):
    try:
        audio, sr = librosa.load(file, sr=16000)

        feat = extract_audio_features(audio, sr)
        if feat is None:
            return "Feature extraction failed"

        pred = model.predict(feat)[0]
        return f"Predicted Class: {categories[pred]}"

    except Exception as e:
        return f"Error: {str(e)}"


# ===============================
# GRADIO UI
# ===============================
interface = gr.Interface(
    fn=predict_audio,
    inputs=gr.Audio(type="filepath"),
    outputs="text",
    title="Audio Classification",
    description="Upload a WAV file to classify audio"
)

interface.launch()