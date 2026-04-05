import pandas as pd
import re

INPUT_FILE = "../data/audio_text_dataset.csv"
OUTPUT_FILE = "../data/clean_audio_text_dataset.csv"

df = pd.read_csv(INPUT_FILE)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_text"] = df["text"].apply(clean_text)

df.to_csv(OUTPUT_FILE, index=False)

print("✅ Cleaned dataset saved successfully!")
print(df.head())
