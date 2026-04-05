import whisper
import os

# Load model
model = whisper.load_model("base")

# Paths
AUDIO_FOLDER = "../data/audio_inputs"
OUTPUT_FOLDER = "../data/text_outputs"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Loop through all audio files
for filename in os.listdir(AUDIO_FOLDER):
    if filename.endswith(".wav"):
        audio_path = os.path.join(AUDIO_FOLDER, filename)
        print(f"Transcribing: {audio_path}")

        result = model.transcribe(audio_path)

        text_file = filename.replace(".wav", ".txt")
        output_path = os.path.join(OUTPUT_FOLDER, text_file)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result["text"])

        print(f"Saved: {output_path}")

print("\n✅ All audio files transcribed successfully!")
