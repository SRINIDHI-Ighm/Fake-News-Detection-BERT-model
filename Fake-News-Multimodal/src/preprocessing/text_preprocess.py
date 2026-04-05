import pandas as pd
from pathlib import Path

# Paths
RAW_PATH = Path("datasets/text/raw")
PROCESSED_PATH = Path("datasets/text/processed")
PROCESSED_PATH.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(RAW_PATH / "data.csv")

print("Original Label Distribution:")
print(df["Label"].value_counts())

# Separate fake and real
fake_df = df[df["Label"] == 0]
real_df = df[df["Label"] == 1]

# Take 700 samples each
fake_sample = fake_df.sample(n=700, random_state=42)
real_sample = real_df.sample(n=700, random_state=42)

# Combine and shuffle
balanced_df = pd.concat([fake_sample, real_sample])
balanced_df = balanced_df.sample(frac=1).reset_index(drop=True)

# Save balanced dataset
balanced_df.to_csv(PROCESSED_PATH / "balanced_news.csv", index=False)

print("\n✅ Balanced dataset created successfully!")
print(balanced_df["Label"].value_counts())
