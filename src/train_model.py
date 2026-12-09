
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project paths
DATA_PATH = Path("data/raw/phishing_email.csv")
MODEL_PATH = Path("models/phishguard_model.pkl")

# Create models folder if it doesn't exist
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("       PHISHGUARD AI - MODEL TRAINING")
print("=" * 50)

# 1. Load dataset
print("\n[1/5] Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

# 2. Validate and clean data
print("\n[2/5] Cleaning dataset...")

required_columns = {"text_combined", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError(f"Missing columns: {required_columns - set(df.columns)}")

df = df[["text_combined", "label"]].dropna().copy()

df["text_combined"] = df["text_combined"].astype(str).str.strip()
df["label"] = pd.to_numeric(df["label"], errors="coerce")

df = df.dropna(subset=["label"])
df = df[df["text_combined"].str.len() >= 10]

if not df["label"].isin([0, 1]).all():
    raise ValueError("Unexpected labels. Expected only 0 and 1.")

df["label"] = df["label"].astype(int)

# Limit unusually large email records
# This helps prevent extremely long messages from consuming excessive memory.
df["text_combined"] = df["text_combined"].str.slice(0, 30000)

# Remove exact duplicate email records
before = len(df)

conflicts = (
    df.groupby("text_combined")["label"]
    .nunique()
)

print("Emails with conflicting labels:", (conflicts > 1).sum())

df = df.drop_duplicates(subset=["text_combined"])

print("Duplicate records removed:", before - len(df))
print("Records available:", len(df))

# 3. Separate text and labels
X = df["text_combined"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Build machine-learning pipeline
print("\n[3/5] Building TF-IDF + Logistic Regression model...")

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            solver="liblinear",
            C=2
        )
    )
])

# 5. Train the model
print("\n[4/5] Training model...")
print("Please wait for training to complete.")

model.fit(X_train, y_train)

# Evaluate on unseen test data
predictions = model.predict(X_test)

print("\n[5/5] Model evaluation")

print("\nAccuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save the complete pipeline
joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH.resolve())

print("\nPHISHGUARD AI TRAINING COMPLETED")
