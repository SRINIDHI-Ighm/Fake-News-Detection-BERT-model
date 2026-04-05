import pandas as pd

# Load datasets
text_df = pd.read_csv("../../datasets/text/processed/balanced_news.csv")
audio_df = pd.read_csv("../data/clean_audio_text_dataset.csv")

# Keep only required columns
text_df = text_df[["Body", "Label"]]
text_df.columns = ["text", "label"]   # rename for consistency
audio_df = audio_df[["clean_text"]]

# Add dummy label for audio data (can change later)
audio_df["label"] = 1   # assuming real for now
audio_df.rename(columns={"clean_text": "text"}, inplace=True)

# Combine both datasets
final_df = pd.concat([text_df, audio_df], ignore_index=True)

# Save merged dataset
OUTPUT_FILE = "../data/final_multimodal_dataset.csv"
final_df.to_csv(OUTPUT_FILE, index=False)

print("✅ Multimodal dataset created successfully!")
print(final_df.sample(5))
print("Total samples:", len(final_df))
