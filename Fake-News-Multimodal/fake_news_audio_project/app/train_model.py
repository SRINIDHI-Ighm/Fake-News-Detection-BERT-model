import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ---------------------------
# Load Dataset
# ---------------------------
DATASET_PATH = "../data/final_multimodal_dataset.csv"
df = pd.read_csv(DATASET_PATH)

# Remove empty rows
df = df.dropna(subset=["text", "label"])

# Shuffle dataset
df = df.sample(frac=1, random_state=42)

X = df["text"]
y = df["label"]


# ---------------------------
# Train Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ---------------------------
# TF-IDF Vectorizer (Improved)
# ---------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=8000,
    ngram_range=(1, 2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# ---------------------------
# Train Model
# ---------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)


# ---------------------------
# Evaluation
# ---------------------------
y_pred = model.predict(X_test_vec)

print("\n✅ Model Training Complete")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# ---------------------------
# Save Model
# ---------------------------
joblib.dump(model, "../models/fake_news_model.pkl")
joblib.dump(vectorizer, "../models/tfidf_vectorizer.pkl")

print("\n💾 Model saved successfully!")
