import whisper
import joblib
import os
import re
import numpy as np

# ---------------------------
# Safe Path Handling
# ---------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "models", "fake_news_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl"))

# ---------------------------
# Clean Text
# ---------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------------------------
# Suspicious Claim Detection
# ---------------------------
def suspicious_claim(text):
    suspicious_words = [
        "cure cancer", "100% guarantee", "miracle",
        "secret government", "instantly", "shocking truth"
    ]

    text = text.lower()
    for word in suspicious_words:
        if word in text:
            return True
    return False

# ---------------------------
# Load Whisper Model
# ---------------------------
whisper_model = whisper.load_model("base")

# ---------------------------
# Audio Path
# ---------------------------
audio_path = os.path.join(BASE_DIR, "data", "audio_inputs", "OSR_us_000_0010_8k.wav")

print("🎤 Transcribing audio...")
result = whisper_model.transcribe(audio_path)
text = result["text"]

print("\nTranscribed Text:")
print(text)

# ---------------------------
# Clean + Vectorize
# ---------------------------
text_clean = clean_text(text)
X = vectorizer.transform([text_clean])

# ---------------------------
# Predict
# ---------------------------
prediction = model.predict(X)[0]
probability = model.predict_proba(X).max() * 100
confidence = round(probability, 2)

# Threshold logic
if confidence < 60 or suspicious_claim(text):
    prediction = 0

print("\n Prediction Result:")
if prediction == 1:
    print(" REAL NEWS")
else:
    print(" FAKE NEWS")

print(f" Confidence Score: {confidence}%")
