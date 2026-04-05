import os
import pandas as pd

TEXT_FOLDER = "../data/text_outputs"
OUTPUT_FILE = "../data/audio_text_dataset.csv"

data = []

for filename in os.listdir(TEXT_FOLDER):
    if filename.endswith(".txt"):
        file_path = os.path.join(TEXT_FOLDER, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
            data.append({
                "file_name": filename,
                "text": text
            })

df = pd.DataFrame(data)
df.to_csv(OUTPUT_FILE, index=False)

print("✅ Dataset created successfully!")
print(df.head())
